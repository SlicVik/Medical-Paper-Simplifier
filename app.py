import os
from flask import Flask, request, jsonify, render_template
from backend.paper_processor import PaperProcessor
from backend.term_detector import MedicalTermDetector
from backend.inference import MedicalSimplifier
from backend.database import SimplificationCache

app = Flask(__name__)

# Initialize models globally
print("Initializing AI Models...")
detector = MedicalTermDetector()
simplifier = MedicalSimplifier()
cache = SimplificationCache()

print("Server Ready")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    STEP 1: Fast pass. Extracts text and finds medical terms.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # 1. Save and Extract
        pdf_path = PaperProcessor.save_uploaded_file(file)
        result = PaperProcessor.extract_text_from_pdf(pdf_path)
        text = PaperProcessor.clean_text(result['text'])

        # 2. Detect Unique Terms (Dual Model runs here - it is fast)
        unique_terms_list = detector.detect_unique_terms(text)

        # 3. Map terms
        placeholder_defs = {term: "" for term in unique_terms_list}

        # 4. Find locations
        highlights = detector.find_all_occurrences(text, placeholder_defs)

        return jsonify({
            'text': text,
            'highlights': highlights
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/define', methods=['POST'])
def define_term():
    """
    STEP 2: Definition Generation.
    """
    data = request.json
    term = data.get('term')
    level = data.get('level', 1)

    if not term:
        return jsonify({'definition': 'Error'})

    try:
        # 1. Check cache (Fast path)
        cached = cache.get(term, level=level)
        if cached:
            return jsonify({'definition': cached, 'cached': True})

        # 2. Generate
        # No Lock needed because threaded=False guarantees serial access
        defi = simplifier.simplify_term(term, level=level)

        cache.set(term, level, defi)
        return jsonify({'definition': defi, 'cached': False})

    except Exception as e:
        print(f"Error defining {term}: {e}")
        return jsonify({'definition': "Definition unavailable."})

if __name__ == '__main__':
    # single threaded works best on my macbook
    app.run(debug=True, threaded=False, use_reloader=False, host='0.0.0.0', port=5001)
