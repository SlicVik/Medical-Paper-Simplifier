"""
Prepare training dataset from collected papers
Extract medical terms and create simplification examples (WITHOUT outputs)
"""
import json
import spacy
from pathlib import Path
import random
from typing import List, Dict
from bs4 import BeautifulSoup

# Load BIOMEDICAL NER model (not just general scientific)
try:
    nlp = spacy.load("en_ner_bc5cdr_md")
    print("Loaded en_ner_bc5cdr_md (diseases & chemicals)")
except:
    print("en_ner_bc5cdr_md not found, trying en_core_sci_md...")
    nlp = spacy.load("en_core_sci_md")
    print("Loaded en_core_sci_md (fallback)")

def extract_text_from_xml(xml_string: str) -> str:
    """
    Parse XML and extract readable text content
    """
    try:
        soup = BeautifulSoup(xml_string, 'xml')

        # Extract title
        title = soup.find('article-title')
        title_text = title.get_text() if title else ""

        # Extract abstract
        abstract = soup.find('abstract')
        abstract_text = abstract.get_text() if abstract else ""

        # Extract body
        body = soup.find('body')
        body_text = body.get_text() if body else ""

        # Combine
        full_text = f"{title_text}\n\n{abstract_text}\n\n{body_text}"

        # Clean whitespace
        full_text = ' '.join(full_text.split())

        return full_text.strip()

    except Exception as e:
        print(f"\nError parsing XML: {e}")
        # Fallback
        soup = BeautifulSoup(xml_string, 'html.parser')
        return soup.get_text()

def extract_medical_terms(text: str) -> List[Dict[str, str]]:
    """
    Extract medical terminology from text
    FIXED: Accepts any entity type, uses better filtering
    """
    if not text or len(text) < 10:
        return []

    # Limit to 100k chars for memory
    doc = nlp(text[:100000])

    medical_terms = []
    seen = set()

    # OPTION 1: If using en_ner_bc5cdr_md (diseases & chemicals)
    # Accept DISEASE and CHEMICAL labels
    target_labels = {'DISEASE', 'CHEMICAL'}

    # OPTION 2: If using en_core_sci_md (generic model)
    # Accept all entities but filter by length and characteristics
    if not any(ent.label_ in target_labels for ent in doc.ents):
        # Fallback: accept all ENTITY labels
        target_labels = {'ENTITY'}

    for ent in doc.ents:
        if ent.label_ in target_labels:
            term_lower = ent.text.lower().strip()

            # Better filtering to exclude junk
            if (term_lower not in seen
                and len(term_lower) > 2
                and not term_lower.isdigit()  # Skip pure numbers
                and not all(c in '.,;:()[]' for c in term_lower)):  # Skip punctuation

                seen.add(term_lower)
                medical_terms.append({
                    'term': term_lower,
                    'type': ent.label_
                })

    return medical_terms

def create_simplification_example(term_dict: Dict, level: int, paper_id: str) -> Dict:
    """Create a training example structure"""
    term = term_dict['term']
    entity_type = term_dict['type']

    level_descriptions = {
        1: "college-educated adult",
        2: "high school student",
        3: "general audience with no medical background"
    }

    audience = level_descriptions[level]
    instruction = f"Explain the medical term '{term}' in simple language for a {audience}. Keep it brief (2-3 sentences), use everyday language, avoid medical jargon, and be accurate but accessible."

    return {
        "instruction": instruction,
        "input": term,
        "output": "",
        "level": level,
        "source_paper": paper_id,
        "term_type": entity_type
    }

def create_training_examples():
    """Create training dataset from collected papers"""

    print("=" * 60)
    print("STEP 1: Loading Papers")
    print("=" * 60)

    try:
        with open("data/collected_papers.json", "r") as f:
            papers = json.load(f)
        print(f"Loaded {len(papers)} papers from JSON file")
    except FileNotFoundError:
        print("Error: data/collected_papers.json not found!")
        print("   Run: python training/collect_pubmed.py")
        return [], []
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format: {e}")
        return [], []

    # Check first paper structure
    if len(papers) > 0:
        first_paper = papers[0]
        print(f"\nFirst paper structure:")
        print(f"   ID: {first_paper.get('id', 'N/A')}")
        print(f"   Topic: {first_paper.get('topic', 'N/A')}")
        print(f"   Has 'text' field: {('text' in first_paper)}")
        if 'text' in first_paper:
            text_preview = first_paper['text'][:100]
            print(f"   Text starts with: {text_preview}...")

    print("\n" + "=" * 60)
    print("STEP 2: Parsing XML and Extracting Text")
    print("=" * 60)

    training_data = []
    all_terms = set()
    papers_with_terms = 0
    total_terms_found = 0

    for i, paper in enumerate(papers):
        paper_id = paper.get('id', f'unknown_{i}')

        # Get XML text from JSON
        xml_text = paper.get("text", "")

        if not xml_text:
            print(f"Paper {paper_id}: No text field")
            continue

        # Parse XML to clean text
        clean_text = extract_text_from_xml(xml_text)

        if not clean_text or len(clean_text) < 100:
            print(f"Paper {paper_id}: Very little text ({len(clean_text)} chars)")
            continue

        # Show details for first paper
        if i == 0:
            print(f"\nSuccessfully parsed first paper!")
            print(f"   Paper ID: {paper_id}")
            print(f"   Cleaned text length: {len(clean_text)} characters")
            print(f"   First 200 chars: {clean_text[:200]}...")

        # Extract medical terms
        terms = extract_medical_terms(clean_text)

        # Show progress
        if i < 5 or i % 10 == 0:
            print(f"Paper {i+1}/{len(papers)}: Found {len(terms)} terms", end="")
            if len(terms) > 0:
                print(f" (e.g., {terms[0]['term']})")
            else:
                print()

        if len(terms) > 0:
            papers_with_terms += 1
            total_terms_found += len(terms)

            # Create training examples (10 terms × 3 levels = 30 examples per paper)
            for term_dict in terms[:10]:
                all_terms.add(term_dict['term'])

                for level in [1, 2, 3]:
                    example = create_simplification_example(
                        term_dict=term_dict,
                        level=level,
                        paper_id=paper_id
                    )
                    training_data.append(example)

    print("\n" + "=" * 60)
    print("STEP 3: Results Summary")
    print("=" * 60)

    print(f"Papers processed: {len(papers)}")
    print(f"Papers with medical terms: {papers_with_terms}")
    print(f"Total terms found: {total_terms_found}")
    print(f"Unique terms: {len(all_terms)}")
    print(f"Training examples created: {len(training_data)}")

    if len(training_data) == 0:
        print("\nERROR: No training examples created!")
        print("\nDebugging steps:")
        print("1. Check if papers contain medical content")
        print("2. Install proper model: pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_ner_bc5cdr_md-0.5.1.tar.gz")
        print("3. Check data/collected_papers.json manually")
        return [], []

    # Show sample terms
    print(f"\nSample unique terms found:")
    for term in list(all_terms)[:10]:
        print(f"   - {term}")

    # Save unique terms
    with open("data/unique_terms.json", "w") as f:
        json.dump(sorted(list(all_terms)), f, indent=2)

    # Shuffle and split
    random.shuffle(training_data)
    split_idx = int(len(training_data) * 0.9)
    train_data = training_data[:split_idx]
    val_data = training_data[split_idx:]

    # Save datasets
    print("\n" + "=" * 60)
    print("STEP 4: Saving Datasets")
    print("=" * 60)

    with open("data/train_dataset.json", "w") as f:
        json.dump(train_data, f, indent=2)

    with open("data/val_dataset.json", "w") as f:
        json.dump(val_data, f, indent=2)

    print(f"Training set: {len(train_data)} examples → data/train_dataset.json")
    print(f"Validation set: {len(val_data)} examples → data/val_dataset.json")
    print(f"Unique terms: {len(all_terms)} → data/unique_terms.json")

    # Summary
    summary = {
        "total_examples": len(training_data),
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "papers_processed": len(papers),
        "papers_with_terms": papers_with_terms,
        "unique_terms": len(all_terms),
        "total_terms_found": total_terms_found,
        "outputs_generated": False
    }

    with open("data/dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary: data/dataset_summary.json")

    # Show example
    if len(train_data) > 0:
        print("\n" + "=" * 60)
        print("Example Training Entry")
        print("=" * 60)
        example = train_data[0]
        print(f"Input: {example['input']}")
        print(f"Level: {example['level']}")
        print(f"Instruction: {example['instruction'][:100]}...")
        print(f"Output: (empty - will be filled by generate_outputs.py)")

    return train_data, val_data

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Medical Paper Training Dataset Preparation")
    print("=" * 60)
    print()

    train_data, val_data = create_training_examples()

    if len(train_data) > 0:
        print("\n" + "=" * 60)
        print("SUCCESS! Dataset preparation complete!")
        print("=" * 60)
        print("\nNext step: Run 'python training/generate_outputs.py'")
        print("   This will use the base LLM to generate explanations")
    else:
        print("\nDataset preparation failed - see errors above")
