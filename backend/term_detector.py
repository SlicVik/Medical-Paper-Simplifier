import spacy
import re
from typing import List, Dict, Set

class MedicalTermDetector:
    def __init__(self):
        print("Loading Clinical Model (Diseases/Chems)...")
        try:
            self.nlp_clinical = spacy.load("en_ner_bc5cdr_md")
        except:
            print("️ Clinical model missing.")

        print("Loading Bio Model (Genes/Proteins)...")
        try:
            self.nlp_bio = spacy.load("en_ner_bionlp13cg_md")
        except:
            print("️ Bio model missing.")

    def detect_unique_terms(self, text: str) -> List[str]:
        """
        Run both models and return a clean list of unique terms.
        Includes strict filtering to prevent garbage definitions.
        """
        # Skip very short texts or metadata blocks
        if len(text) < 10: return []

        doc1 = self.nlp_clinical(text)
        doc2 = self.nlp_bio(text)

        all_spans = []

        # Labels
        clinical_labels = ['DISEASE', 'CHEMICAL']
        bio_labels = ['GENE_OR_GENE_PRODUCT', 'ORGAN', 'CANCER', 'CELL', 'TISSUE']

        for ent in doc1.ents:
            if ent.label_ in clinical_labels:
                all_spans.append(ent)

        for ent in doc2.ents:
            if ent.label_ in bio_labels:
                all_spans.append(ent)

        filtered_spans = spacy.util.filter_spans(all_spans)

        unique_terms = set()
        for span in filtered_spans:
            term = span.text.strip()

            # --- STRICT SANITIZATION ---
            # 1. Length check (ignore "a", "pH", "IV")
            if len(term) < 3: continue

            # 2. Ignore terms with numbers only (e.g. "2024")
            if term.isdigit(): continue

            # 3. Ignore URL fragments or file paths
            if any(x in term for x in ['http', 'www', '.com', '.org', '/', '\\']): continue

            # 4. Ignore common garbage chars
            if any(x in term for x in ['@', '©', '™', '[', ']']): continue

            unique_terms.add(term)

        return list(unique_terms)

    def find_all_occurrences(self, text: str, definitions: Dict[str, str]) -> List[Dict]:
        """
        Finds ALL start/end indices of the defined terms.
        Uses Regex Word Boundaries (\b) to prevent partial matches.
        """
        highlights = []
        sorted_terms = sorted(definitions.keys(), key=len, reverse=True)
        mask = [False] * len(text)

        for term in sorted_terms:
            # Escape special regex chars in the term (like + in a chemical name)
            safe_term = re.escape(term)

            # Use word boundaries so "at" doesn't match inside "cat"
            # Exceptions: If term has symbols (like COVID-19), \b might fail at the symbol
            # But for standard words, \b is safer.
            pattern = r'\b' + safe_term + r'\b'

            try:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    start, end = match.span()

                    if not any(mask[start:end]):
                        for i in range(start, end):
                            mask[i] = True

                        highlights.append({
                            'start': start,
                            'end': end,
                            'term': term,
                            'definition': definitions[term]
                        })
            except re.error:
                continue # Skip bad regex terms

        return sorted(highlights, key=lambda x: x['start'])
