import psycopg2
from psycopg2.extras import execute_values, Json
from contextlib import contextmanager
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manage PostgreSQL database connections and operations"""
    
    def __init__(self, config):
        self.config = config
        self.conn = None
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        conn = psycopg2.connect(**self.config)
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            conn.close()
    
    def insert_document(self, title, source, content, metadata):
        """Insert document and return document_id"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (title, source, content, metadata)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (title, source, content, Json(metadata))
                )
                document_id = cur.fetchone()[0]
                logger.info(f"✓ Inserted document: {title} (ID: {document_id})")
                return document_id
    
    def insert_chunks_batch(self, chunks_data):
        """Batch insert text chunks"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO chunks 
                    (document_id, content, embedding, chunk_index, metadata, token_count)
                    VALUES %s
                    """,
                    [
                        (
                            chunk['document_id'],
                            chunk['content'],
                            chunk['embedding'],
                            chunk['chunk_index'],
                            Json(chunk['metadata']),
                            chunk['token_count']
                        )
                        for chunk in chunks_data
                    ]
                )
                logger.info(f"✓ Inserted {len(chunks_data)} chunks")
    
    def insert_images_batch(self, images_data):
        """Batch insert images"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO images 
                    (document_id, image_path, description, embedding, metadata)
                    VALUES %s
                    """,
                    [
                        (
                            img['document_id'],
                            img['image_path'],
                            img['description'],
                            img['embedding'],
                            Json(img['metadata'])
                        )
                        for img in images_data
                    ]
                )
                logger.info(f"✓ Inserted {len(images_data)} images")
    
    def insert_tables_batch(self, tables_data):
        """Batch insert tables"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO tables 
                    (document_id, table_markdown, table_json, summary, embedding, metadata)
                    VALUES %s
                    """,
                    [
                        (
                            table['document_id'],
                            table['table_markdown'],
                            Json(table['table_json']),
                            table['summary'],
                            table['embedding'],
                            Json(table['metadata'])
                        )
                        for table in tables_data
                    ]
                )
                logger.info(f"✓ Inserted {len(tables_data)} tables")
    
    def search_similar_chunks(self, query_embedding, limit=5):
        """Search for similar text chunks"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT c.id, c.content, c.metadata, d.title, d.source,
                           1 - (c.embedding <=> %s::vector) as similarity
                    FROM chunks c
                    JOIN documents d ON c.document_id = d.id
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, limit)
                )
                return cur.fetchall()
    
    def search_similar_images(self, query_embedding, limit=3):
        """Search for similar images"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT i.id, i.image_path, i.description, i.metadata, d.title,
                           1 - (i.embedding <=> %s::vector) as similarity
                    FROM images i
                    JOIN documents d ON i.document_id = d.id
                    ORDER BY i.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, limit)
                )
                return cur.fetchall()
    
    def search_similar_tables(self, query_embedding, limit=3):
        """Search for similar tables"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT t.id, t.table_markdown, t.summary, t.metadata, d.title,
                           1 - (t.embedding <=> %s::vector) as similarity
                    FROM tables t
                    JOIN documents d ON t.document_id = d.id
                    ORDER BY t.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, limit)
                )
                return cur.fetchall()