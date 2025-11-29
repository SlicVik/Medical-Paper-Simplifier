"""
Debug script to check XML structure in collected papers
"""
import json
from bs4 import BeautifulSoup

# Load papers
with open("data/collected_papers.json", "r") as f:
    papers = json.load(f)

print(f"Total papers: {len(papers)}")
print("\n" + "="*60)

# Check first paper
first_paper = papers[0]
print("FIRST PAPER:")
print(f"ID: {first_paper.get('id')}")
print(f"Topic: {first_paper.get('topic')}")
print(f"Text field exists: {'text' in first_paper}")
print(f"Text length: {len(first_paper.get('text', ''))}")

xml_text = first_paper.get('text', '')

# Show first 500 characters
print("\nFirst 500 characters of text field:")
print(xml_text[:500])
print("\n" + "="*60)

# Try parsing with different parsers
print("\nTrying different XML parsers:")

# Try 1: lxml-xml
try:
    soup = BeautifulSoup(xml_text, 'lxml-xml')
    print(" lxml-xml parser: SUCCESS")

    # Try to find elements
    article_title = soup.find('article-title')
    print(f"   Found article-title: {article_title is not None}")
    if article_title:
        print(f"   Title: {article_title.get_text()[:100]}")

    abstract = soup.find('abstract')
    print(f"   Found abstract: {abstract is not None}")
    if abstract:
        print(f"   Abstract preview: {abstract.get_text()[:100]}")

    body = soup.find('body')
    print(f"   Found body: {body is not None}")
    if body:
        body_text = body.get_text()
        print(f"   Body length: {len(body_text)} chars")
        print(f"   Body preview: {body_text[:200]}")

except Exception as e:
    print(f" lxml-xml parser: FAILED - {e}")

print("\n" + "="*60)

# Try 2: xml parser
try:
    soup = BeautifulSoup(xml_text, 'xml')
    print(" xml parser: SUCCESS")

    article_title = soup.find('article-title')
    print(f"   Found article-title: {article_title is not None}")

    abstract = soup.find('abstract')
    print(f"   Found abstract: {abstract is not None}")

    body = soup.find('body')
    print(f"   Found body: {body is not None}")

except Exception as e:
    print(f" xml parser: FAILED - {e}")

print("\n" + "="*60)

# Try 3: html.parser (more forgiving)
try:
    soup = BeautifulSoup(xml_text, 'html.parser')
    print(" html.parser: SUCCESS")

    article_title = soup.find('article-title')
    print(f"   Found article-title: {article_title is not None}")

    # Just get all text
    all_text = soup.get_text()
    print(f"   Total text extracted: {len(all_text)} chars")
    print(f"   Text preview: {all_text[:300]}")

except Exception as e:
    print(f" html.parser: FAILED - {e}")

print("\n" + "="*60)
print("\nNow testing SciSpacy on extracted text...")

# Test with actual text
try:
    import spacy
    nlp = spacy.load("en_core_sci_md")

    soup = BeautifulSoup(xml_text, 'html.parser')
    text = soup.get_text()

    # Clean text
    text = ' '.join(text.split())

    print(f"Cleaned text length: {len(text)} chars")
    print(f"First 300 chars: {text[:300]}")

    # Process with SciSpacy (limit to 50k chars)
    doc = nlp(text[:50000])

    print(f"\n SciSpacy processed successfully!")
    print(f"Total entities found: {len(doc.ents)}")

    # Show first 20 entities
    medical_ents = [ent for ent in doc.ents if ent.label_ in ['DISEASE', 'CHEMICAL', 'GENE_OR_GENE_PRODUCT']]
    print(f"Medical entities found: {len(medical_ents)}")

    if medical_ents:
        print("\nFirst 10 medical terms:")
        for ent in medical_ents[:10]:
            print(f"   - {ent.text} ({ent.label_})")
    else:
        print("\n️  No medical entities found!")
        print("Showing all entities found:")
        for ent in doc.ents[:10]:
            print(f"   - {ent.text} ({ent.label_})")

except Exception as e:
    print(f" SciSpacy test FAILED: {e}")
    import traceback
    traceback.print_exc()
