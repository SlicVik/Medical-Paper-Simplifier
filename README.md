# Medical Research Paper Simplifier & Analyzer

A Python-based AI tool that parses complex medical PDFs and provides context-aware definitions for technical terminology using a fine-tuned Qwen LLM.

---

## Overview

Reading medical research papers can be daunting due to the density of technical jargon. This application acts as a bridge between complex academic literature and accessibility. It allows users to upload a medical research paper (PDF), automatically identifies key entities (Diseases, Genes, Proteins), and generates clear, simplified explanations for each term using a custom fine-tuned Large Language Model (LLM).

## Key Features

* **PDF Parsing:** Extracts raw text from standard medical journal formats.
* **Named Entity Recognition (NER):** Utilizes a pre-trained spaCy model to identify and categorize specific medical terms (Genes, Proteins, Diseases).
* **Contextual Definitions:** Generates definitions tailored to the specific context of the paper using a fine-tuned Qwen 2.5-1.5B-Instruct model.
* **Simplicity Scaling:** Capable of explaining terms at varying levels of complexity for different audiences.

## Tech Stack

* **Language:** Python 3.10+
* **Frontend:** Streamlit
* **ML Frameworks:** PyTorch, Hugging Face Transformers
* **NLP Tools:** spaCy
* **Model Architecture:** Qwen 2.5-1.5-Instruct (Fine-tuned)

---

## Model Architecture & Training

This project utilizes a dual-model approach to ensure accuracy and relevance:

### 1. Entity Extraction (spaCy)
A ScispaCy model is used to parse the document structure and identify medical entities.

### 2. Definition Generation (Custom Qwen LLM)
For generating definitions, I fine-tuned the Qwen 2.5-1.5-Instruct model. This specific model size was chosen to balance performance with local hardware constraints (CPU/RAM limitations), ensuring the application can run on standard consumer hardware without requiring heavy GPU clusters or Apple MLX support.

**Training Pipeline:**
1.  **Data Collection:** Scraped open-access medical articles from PubMed.
2.  **Dataset Preparation:** Cleaned and formatted text to create instruction-response pairs suitable for medical definition tasks.
3.  **Fine-Tuning:** Trained using PyTorch and the Transformers library (optimized for non-Silicon/CUDA constraints on the host machine).

---

## Installation & Setup

Follow these steps to run the application locally.

### Prerequisites
* Python 3.12
