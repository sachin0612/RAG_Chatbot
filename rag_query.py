# rag_query.py → FINAL 100% WORKING VERSION (2025 EDITION)

from typing import Dict, Any, List, Optional
import logging
from pipeline import RAGPipeline
from config import DB_CONFIG, GROQ_API_KEY, EMBEDDING_MODEL

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGQueryEngine:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.db = pipeline.db
        self.embedder = pipeline.embedder
        self.llm = pipeline.llm
        logger.info("RAG Query Engine initialized")

    def query(self, question: str, top_k_chunks: int = 10, top_k_images: int = 5, top_k_tables: int = 5):
        logger.info(f"\n{'='*80}")
        logger.info(f"RAG QUERY: {question}")
        logger.info(f"{'='*80}")

        # Generate query embedding
        query_embedding = self.embedder.generate_embedding(question)
        if not query_embedding:
            return {"error": "Failed to generate query embedding"}

        # Search with fallback
        chunks = self._search_with_fallback("chunks", query_embedding, top_k_chunks)
        images = self._search_with_fallback("images", query_embedding, top_k_images)
        tables = self._search_with_fallback("tables", query_embedding, top_k_tables)

        logger.info(f"Retrieved → {len(chunks)} chunks, {len(images)} images, {len(tables)} tables")

        # Build context
        context = self._build_context(chunks, images, tables)
        if not any([chunks, images, tables]):
            context_text = "No relevant content found in the database."
        else:
            context_text = context

        # Generate answer
        answer = self._generate_answer(question, context_text)

        return {
            'question': question,
            'answer': answer,
            'metadata': {
                'chunks_used': len(chunks),
                'images_used': len(images),
                'tables_used': len(tables),
                'total_retrieved': len(chunks) + len(images) + len(tables)
            }
        }

    def _search_with_fallback(self, table_type: str, query_embedding, limit: int):
        """Search with pgvector + fallback to top rows if no close matches"""
        query_emb = query_embedding

        with self.db.get_connection() as conn:
            with conn.cursor() as cur:
                if table_type == "chunks":
                    sql = """
                        SELECT c.id, c.content, c.metadata, d.title, d.source,
                               1 - (c.embedding <=> %s::vector) as similarity
                        FROM chunks c
                        JOIN documents d ON c.document_id = d.id
                        ORDER BY c.embedding <=> %s::vector
                        LIMIT %s
                    """
                elif table_type == "images":
                    sql = """
                        SELECT i.id, i.image_path, i.description, i.metadata, d.title,
                               1 - (i.embedding <=> %s::vector) as similarity
                        FROM images i
                        JOIN documents d ON i.document_id = d.id
                        ORDER BY i.embedding <=> %s::vector
                        LIMIT %s
                    """
                elif table_type == "tables":
                    sql = """
                        SELECT t.id, t.table_markdown, t.summary, t.metadata, d.title,
                               1 - (t.embedding <=> %s::vector) as similarity
                        FROM tables t
                        JOIN documents d ON t.document_id = d.id
                        ORDER BY t.embedding <=> %s::vector
                        LIMIT %s
                    """

                cur.execute(sql, (query_emb, query_emb, limit))
                results = cur.fetchall()

                # Fallback: agar kuch nahi mila toh top rows return kar do
                if not results:
                    logger.info(f"No close {table_type} found → using fallback (top {limit})")
                    fallback_sql = sql.split("ORDER BY")[0] + "ORDER BY c.id LIMIT %s" if table_type == "chunks" else \
                                   sql.split("ORDER BY")[0].replace("c.", "i." if table_type == "images" else "t.") + "ORDER BY id LIMIT %s"
                    cur.execute(fallback_sql.replace("1 - (c.embedding <=> %s::vector) as similarity", "0.0 as similarity")
                                       .replace("1 - (i.embedding <=> %s::vector) as similarity", "0.0 as similarity")
                                       .replace("1 - (t.embedding <=> %s::vector) as similarity", "0.0 as similarity"),
                                (limit,))
                    results = cur.fetchall()

                return results

    def _build_context(self, chunks, images, tables):
        parts = ["RELEVANT CONTEXT FROM DOCUMENT:\n"]

        for i, row in enumerate(chunks, 1):
            content = row[1]
            title = row[3]
            page = row[2].get('page_number', '?') if isinstance(row[2], dict) else '?'
            sim = row[5] if len(row) > 5 else 0.0
            parts.append(f"[Text {i}] Page {page} | {title} | Score: {sim:.3f}\n{content}\n")

        for i, row in enumerate(images, 1):
            desc = row[2]
            title = row[4]
            page = row[3].get('page_number', '?') if isinstance(row[3], dict) else '?'
            parts.append(f"[Image {i}] Page {page} | {title}\nDescription: {desc}\n")

        for i, row in enumerate(tables, 1):
            summary = row[2]
            title = row[4]
            page = row[3].get('page_number', '?') if isinstance(row[3], dict) else '?'
            parts.append(f"[Table {i}] Page {page} | {title}\nSummary: {summary}\n")

        return "\n".join(parts)

    def _generate_answer(self, question: str, context: str) -> str:
        prompt = f"""
You are an expert assistant. Answer the question using ONLY the context below from company documents.

QUESTION: {question}

CONTEXT:
{context}

INSTRUCTIONS:
- Answer in clear English
- If no relevant info, say: "Mujhe iske baare mein document mein nahi mila"
- Mention page numbers if available
- Be concise but complete

ANSWER:
"""

        try:
            response = self.llm.client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1500
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"LLM Error: {e}")
            return "Sorry bhai, answer generate karte waqt error aa gaya."

    def interactive(self):
        print("\n" + "="*80)
        print("RAG CHAT MODE (Type 'quit' to exit)")
        print("="*80)
        while True:
            q = input("\nTera Sawal: ").strip()
            if q.lower() in ["quit", "exit", "bye"]:
                print("Bye bhai! RAG band ho raha hai")
                break
            if not q:
                continue
            result = self.query(q)
            print("\n" + "JAWAB:".center(80))
            print(result['answer'])
            print(f"\nSources: {result['metadata']['total_retrieved']} items used")
            print("-"*80)


# ============================================
# RUN KARNE KE LIYE
# ============================================
if __name__ == "__main__":
    pipeline = RAGPipeline(
        db_config=DB_CONFIG,
        groq_api_key=GROQ_API_KEY,
        embedding_model=EMBEDDING_MODEL
    )

    engine = RAGQueryEngine(pipeline)
    
    # Test query
    print("TESTING RAG...")
    result = engine.query("What is the main topic of the document?")
    print("\n" + "="*80)
    print("TEST RESULT")
    print("="*80)
    print(result['answer'])
    print(f"\nUsed: {result['metadata']['total_retrieved']} sources")

    # Interactive mode
    engine.interactive()