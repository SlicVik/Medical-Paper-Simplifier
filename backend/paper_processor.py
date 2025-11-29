import pdfplumber
from pathlib import Path
from typing import Dict
import tempfile
import re
from collections import Counter

class PaperProcessor:
    @staticmethod
    def extract_text_from_pdf(pdf_path: str) -> Dict[str, str]:
        """
        Extracts text using PDFPlumber with strict Font Size Filtering.
        This automatically drops superscripts (citations) and tiny artifacts.
        """
        full_text = ""
        metadata = {}

        try:
            with pdfplumber.open(pdf_path) as pdf:
                metadata = {
                    'num_pages': len(pdf.pages),
                    'title': pdf.metadata.get('Title', 'Unknown'),
                    'author': pdf.metadata.get('Author', 'Unknown')
                }

                # 1. CALIBRATION STEP: Find the "Body Text" font size
                # We scan a middle page to find the most common character height.
                # Anything significantly smaller than this is likely a citation/superscript.
                reference_page_idx = min(len(pdf.pages) // 2, 1)
                ref_page = pdf.pages[reference_page_idx]

                # Collect all character heights
                heights = [c['height'] for c in ref_page.chars]
                if heights:
                    common_height = Counter(heights).most_common(1)[0][0]
                    # Threshold: Filter text smaller than 85% of body text size
                    min_size_threshold = common_height * 0.85
                else:
                    min_size_threshold = 0

                # 2. EXTRACTION LOOP
                for page in pdf.pages:
                    # Define filter function
                    def drop_garbage(obj):
                        if obj['object_type'] == 'char':
                            # Drop tiny text (citations/superscripts)
                            if obj['height'] < min_size_threshold:
                                return False

                            # Drop Headers (Top 5%)
                            if obj['top'] < page.height * 0.05:
                                return False

                            # Drop Footers (Bottom 5%)
                            if obj['bottom'] > page.height * 0.95:
                                return False

                        return True

                    # Filter the page content BEFORE extracting text
                    clean_page = page.filter(drop_garbage)

                    # Extract with simple layout preservation
                    # x_tolerance=2 allows slightly wider gaps (fixes "word merged" issues)
                    page_text = clean_page.extract_text(x_tolerance=2, layout=False)

                    if page_text:
                        # Basic cleanup
                        page_text = PaperProcessor.clean_block(page_text)
                        full_text += page_text + "\n\n"

        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")

        return {
            'text': full_text,
            'metadata': metadata
        }

    @staticmethod
    def clean_block(text: str) -> str:
        """
        Cleans hyphenation and brackets
        """
        # Fix hyphenation at line breaks (treat- \n ment -> treatment)
        text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

        # Collapse multiple spaces
        text = re.sub(r'\s+', ' ', text)

        # Remove remaining bracket citations [12] that survived font filtering
        text = re.sub(r'\[\s*\d+(?:[,\-]\s*\d+)*\s*\]', '', text)

        return text.strip()

    @staticmethod
    def save_uploaded_file(uploaded_file) -> str:
        filename = getattr(uploaded_file, 'name', None) or getattr(uploaded_file, 'filename', 'uploaded.pdf')
        suffix = Path(filename).suffix

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            if hasattr(uploaded_file, 'read'):
                uploaded_file.seek(0)
                content = uploaded_file.read()
            elif hasattr(uploaded_file, 'getvalue'):
                content = uploaded_file.getvalue()
            else:
                raise ValueError("Unsupported file object type")
            tmp_file.write(content)
            return tmp_file.name

    @staticmethod
    def clean_text(text: str) -> str:
        """Final cleanup pass"""
        # Remove References section
        ref_pattern = re.compile(r'\n\s*(?:References|Bibliography|Citations)\s*\n', re.IGNORECASE)
        match = ref_pattern.search(text)
        if match:
            text = text[:match.start()]

        return text.strip()
