"""
Collect medical papers from PubMed Central for training data
"""
from Bio import Entrez
import time
import json
import os
from pathlib import Path

# IMPORTANT: Add your email (required by NCBI)
Entrez.email = "your.email@example.com"  # ← CHANGE THIS!

def search_pubmed(query, max_results=100):
    """Search PubMed for papers"""
    print(f"🔍 Searching PubMed for: {query}")

    handle = Entrez.esearch(
        db="pmc",  # PubMed Central (full text)
        term=query,
        retmax=max_results,
        retmode="xml"
    )

    results = Entrez.read(handle)
    handle.close()

    id_list = results["IdList"]
    print(f"Found {len(id_list)} papers")

    return id_list

def fetch_paper_text(paper_id):
    """Fetch full text of a paper"""
    try:
        handle = Entrez.efetch(
            db="pmc",
            id=paper_id,
            rettype="xml",
            retmode="xml"
        )

        paper_xml = handle.read()
        handle.close()

        # Extract text (simplified - just get raw content)
        # In production, you'd parse XML properly
        return paper_xml.decode('utf-8')

    except Exception as e:
        print(f" Error fetching {paper_id}: {e}")
        return None

def collect_papers(num_papers=50):
    """Collect papers on various medical topics"""

    # Medical topics to search
    topics = [
        "cardiology heart disease",
        "neurology brain",
        "oncology cancer",
        "pulmonology respiratory",
        "gastroenterology digestive",
        "endocrinology diabetes",
        "nephrology kidney",
        "immunology immune system"
    ]

    papers_per_topic = num_papers // len(topics)
    all_papers = []

    data_dir = Path("data/papers")
    data_dir.mkdir(parents=True, exist_ok=True)

    for topic in topics:
        print(f"\n📚 Collecting papers on: {topic}")

        # Search for papers
        paper_ids = search_pubmed(topic, papers_per_topic)

        # Fetch each paper
        for i, paper_id in enumerate(paper_ids):
            print(f"  Fetching paper {i+1}/{len(paper_ids)}...", end="\r")

            text = fetch_paper_text(paper_id)

            if text:
                paper_data = {
                    "id": paper_id,
                    "topic": topic,
                    "text": text
                }

                all_papers.append(paper_data)

                # Save individual paper
                with open(data_dir / f"paper_{paper_id}.json", "w") as f:
                    json.dump(paper_data, f)

            # Be nice to NCBI servers - wait between requests
            time.sleep(0.5)

        print(f"\n Collected {len(paper_ids)} papers on {topic}")

    # Save all papers
    with open("data/collected_papers.json", "w") as f:
        json.dump(all_papers, f, indent=2)

    print(f"\n🎉 Total papers collected: {len(all_papers)}")
    print(f"📁 Saved to: data/collected_papers.json")

    return all_papers

if __name__ == "__main__":
    print("=" * 60)
    print("PubMed Medical Paper Collector")
    print("=" * 60)

    # Start with 50 papers (increase later)
    papers = collect_papers(num_papers=50)

    print("\n Collection complete!")
    print("Next step: Run prepare_dataset.py to create training data")
