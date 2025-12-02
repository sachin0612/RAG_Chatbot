# ============================================
# main.py - FINAL PRODUCTION ENTRY POINT (2025)
# ============================================

import os
from pipeline import RAGPipeline
from config import DB_CONFIG, GROQ_API_KEY, EMBEDDING_MODEL
import logging

# CONFIG
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def display_search_results(results):
    """Beautiful console output for search results"""
    print("\n" + "═"*80)
    print(" MULTI-MODAL RAG SEARCH RESULTS")
    print("═"*80)
    
    # Text Chunks
    print(f"\nTEXT CHUNKS ({len(results['chunks'])} found):")
    print("─"*80)
    for i, c in enumerate(results['chunks'], 1):
        page = c.get('page') or '?'
        print(f"\n{i}. [Score: {c['similarity']:.3f}] Page {page}")
        print(f"   📄 {c['document_title']}")
        print(f"   → {c['content'][:300].strip()}...")
    
    # Images
    print(f"\nIMAGES ({len(results['images'])} found):")
    print("─"*80)
    for i, img in enumerate(results['images'], 1):
        page = img.get('page') or '?'
        print(f"\n{i}. [Score: {img['similarity']:.3f}] Page {page}")
        print(f"   🖼️  {img['document_title']}")
        print(f"   📍 {os.path.basename(img['image_path'])}")
        print(f"   💬 {img['description'][:200].strip()}...")
    
    # Tables
    print(f"\nTABLES ({len(results['tables'])} found):")
    print("─"*80)
    for i, table in enumerate(results['tables'], 1):
        page = table.get('page') or '?'
        print(f"\n{i}. [Score: {table['similarity']:.3f}] Page {page}")
        print(f"   📊 {table['document_title']}")
        print(f"   Summary: {table['summary'][:250].strip()}...")
        if len(table['table_markdown']) < 300:
            print(f"   Table:\n{table['table_markdown']}")

    print("\n" + "═"*80)
    print("SEARCH COMPLETE!")
    print("═"*80)


def main():
    """Main entry point — Tu bas ye file chalayega!"""
    
    print("INITIALIZING YOUR NUCLEAR RAG SYSTEM...")
    
    # Initialize the beast
    pipeline = RAGPipeline(
        db_config=DB_CONFIG,
        groq_api_key=GROQ_API_KEY,
        embedding_model=EMBEDDING_MODEL
    )
    
    while True:
        print("\n" + "="*60)
        print("RAG SYSTEM READY")
        print("="*60)
        print("1. Ingest PDF")
        print("2. Search")
        print("3. Exit")
        choice = input("\nChoose (1/2/3): ").strip()
        
        if choice == "1":
            pdf_path = input("Enter PDF path: ").strip().strip('"\'')
            if not os.path.exists(pdf_path):
                print("PDF not found!")
                continue
            title = input("Document title (optional): ").strip() or None
            if title == "":
                title = None
                
            try:
                print("INGESTING PDF... (ye thoda time lega)")
                doc_id = pipeline.process_document(pdf_path, title)
                print(f"\nSUCCESS! Document ingested with ID: {doc_id}")
            except Exception as e:
                print(f"Ingestion failed: {e}")
                
        elif choice == "2":
            query = input("\nAsk your question: ").strip()
            if not query:
                print("Query empty!")
                continue
                
            try:
                print("SEARCHING ACROSS TEXT + IMAGES + TABLES...")
                results = pipeline.search(query)
                display_search_results(results)
            except Exception as e:
                print(f"Search failed: {e}")
                
        elif choice == "3" or choice.lower() == "exit":
            print("\nBYE BHAI! Tera RAG empire ready hai!")
            break
        else:
            print("Invalid choice!")


if __name__ == "__main__":
    main()