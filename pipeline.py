# pipeline.py → FINAL 100% WORKING & PRODUCTION-GRADE VERSION

import logging
from typing import Optional, Dict, Any
from database import DatabaseManager
from pdf_parser import PDFParser
from llm_processor import LLMProcessor
from embeddings import EmbeddingGenerator

# ← YE SABSE ZAROORI IMPORTS ADD KAR DE
from config import EMBEDDING_MODEL  # ya direct likh do: EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGPipeline:
    """Complete RAG pipeline orchestrator — Production Ready 2025"""
    
    def __init__(self, db_config: dict, groq_api_key: str, embedding_model: str = EMBEDDING_MODEL):
        self.db = DatabaseManager(db_config)
        self.parser = PDFParser(chunk_size=512)  # ← 512 best for all-MiniLM-L6-v2
        self.llm = LLMProcessor(groq_api_key)
        self.embedder = EmbeddingGenerator(model_name=embedding_model)
        
        logger.info(f"RAG Pipeline initialized with embedding model: {embedding_model}")

    def process_document(self, pdf_path: str, document_title: Optional[str] = None) -> int:
        """
        Complete pipeline: Parse → LLM → Embed → Store
        Returns document_id
        """
        logger.info("\n" + "="*80)
        logger.info("STARTING FULL RAG INGESTION PIPELINE")
        logger.info("="*80)
        
        try:
            # Step 1: Parse PDF
            logger.info("Step 1: Parsing PDF with Docling...")
            parsed_data = self.parser.parse_pdf(pdf_path, document_title)
            
            # Step 2: Insert Document
            logger.info("Step 2: Inserting document metadata...")
            document_id = self.db.insert_document(
                title=parsed_data['document']['title'],
                source=parsed_data['document']['source'],
                content=parsed_data['document']['content'],
                metadata=parsed_data['document']['metadata']
            )
            
            total_chunks = len(parsed_data['chunks'])
            total_images = len(parsed_data['images'])
            total_tables = len(parsed_data['tables'])
            logger.info(f"Document ID: {document_id} | Chunks: {total_chunks} | Images: {total_images} | Tables: {total_tables}")

            # Step 3: Process Images
            if total_images > 0:
                logger.info(f"Step 3: Generating descriptions for {total_images} images...")
                images_with_desc = self.llm.process_images_batch(parsed_data['images'])
                logger.info(f"Step 4: Generating embeddings for {total_images} images...")
                images_with_emb = self.embedder.embed_images(images_with_desc)
                
                for img in images_with_emb:
                    img['document_id'] = document_id
                self.db.insert_images_batch(images_with_emb)
                logger.info(f"Inserted {len(images_with_emb)} images")

            # Step 4: Process Tables
            if total_tables > 0:
                logger.info(f"Step 5: Generating summaries for {total_tables} tables...")
                tables_with_summary = self.llm.process_tables_batch(parsed_data['tables'])
                logger.info(f"Step 6: Generating embeddings for {total_tables} tables...")
                tables_with_emb = self.embedder.embed_tables(tables_with_summary)
                
                for table in tables_with_emb:
                    table['document_id'] = document_id
                self.db.insert_tables_batch(tables_with_emb)
                logger.info(f"Inserted {len(tables_with_emb)} tables")

            # Step 5: Process Text Chunks
            if total_chunks > 0:
                logger.info(f"Step 7: Generating embeddings for {total_chunks} text chunks...")
                chunks_with_emb = self.embedder.embed_chunks(parsed_data['chunks'])
                
                for chunk in chunks_with_emb:
                    chunk['document_id'] = document_id
                self.db.insert_chunks_batch(chunks_with_emb)
                logger.info(f"Inserted {len(chunks_with_emb)} chunks")

            logger.info("\n" + "="*80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info(f"Document ID: {document_id}")
            logger.info("="*80)
            
            return document_id

        except Exception as e:
            logger.error(f"PIPELINE FAILED: {e}", exc_info=True)
            raise

    def search(self, query: str, top_k_chunks: int = 5, top_k_images: int = 3, top_k_tables: int = 3) -> Dict[str, Any]:
        """Multi-modal search across text, images, and tables"""
        logger.info(f"\nSearching: '{query}'")
        
        query_embedding = self.embedder.generate_embedding(query)
        if query_embedding is None or len(query_embedding) != 384:
            logger.error("Failed to generate valid query embedding")
            return {"error": "Embedding generation failed"}

        # Parallel search
        chunks = self.db.search_similar_chunks(query_embedding, top_k_chunks)
        images = self.db.search_similar_images(query_embedding, top_k_images)
        tables = self.db.search_similar_tables(query_embedding, top_k_tables)

        results = {
            'query': query,
            'chunks': [
                {
                    'content': row[1],
                    'document_title': row[3],
                    'source': row[4],
                    'page': row[2].get('page_number'),
                    'similarity': round(row[5], 4),
                    'chunk_index': row[0]
                } for row in chunks
            ],
            'images': [
                {
                    'image_path': row[1],
                    'description': row[2],
                    'page': row[3].get('page_number'),
                    'document_title': row[4],
                    'similarity': round(row[5], 4)
                } for row in images
            ],
            'tables': [
                {
                    'summary': row[2],
                    'table_markdown': row[1],
                    'page': row[3].get('page_number'),
                    'document_title': row[4],
                    'similarity': round(row[5], 4)
                } for row in tables
            ]
        }
        
        logger.info(f"Search complete → {len(results['chunks'])} text, {len(results['images'])} images, {len(results['tables'])} tables")
        return results