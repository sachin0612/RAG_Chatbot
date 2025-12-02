from sentence_transformers import SentenceTransformer
import torch
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default configuration
DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 8


class EmbeddingGenerator:    
    def __init__(self, model_name=DEFAULT_MODEL, device=None, cache_folder=None):
        """
        Initialize Sentence Transformer model
        
        Args:
            model_name: HuggingFace model name
                - "all-MiniLM-L6-v2" (384 dims, fast, recommended)
                - "all-mpnet-base-v2" (768 dims, higher quality)
                - "paraphrase-multilingual-MiniLM-L12-v2" (384 dims, multilingual)
            device: 'cuda', 'cpu', or None (auto-detect)
            cache_folder: Custom cache location for models
        """
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.model_name = model_name
        
        logger.info(f"{'='*60}")
        logger.info(f"Initializing Embedding Generator")
        logger.info(f"{'='*60}")
        logger.info(f"Model: {model_name}")
        logger.info(f"Device: {device}")
        
        if device == 'cuda':
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU: {gpu_name}")
        
        # Load model
        try:
            self.model = SentenceTransformer(
                model_name, 
                device=device,
                cache_folder=cache_folder
            )
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            logger.info(f"✓ Model loaded successfully")
            logger.info(f"Embedding Dimension: {self.embedding_dim}")
            logger.info(f"{'='*60}\n")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def generate_embedding(self, text):
        """
        Generate embedding for a single text
        
        Args:
            text: Input text string
            
        Returns:
            List of floats (embedding vector)
        """
        if not text or not isinstance(text, str):
            logger.warning(f"Invalid text input: {text}")
            return None
        
        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True
            )
            return embedding.tolist()
            
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None
    
    def generate_embeddings_batch(self, texts, batch_size=DEFAULT_BATCH_SIZE, show_progress=True):
        """
        Generate embeddings for multiple texts in batches
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
                - Higher = faster but more memory
                - 32 is good for most GPUs
                - 8-16 for CPU or limited memory
            show_progress: Show progress bar
            
        Returns:
            List of embeddings (list of lists)
        """
        if not texts:
            logger.warning("Empty text list provided")
            return []
        
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress,
                normalize_embeddings=True
            )
            
            return [emb.tolist() for emb in embeddings]
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            # Return None for each text on failure
            return [None] * len(texts)
    
    def embed_chunks(self, chunks_data, batch_size=DEFAULT_BATCH_SIZE):
        """
        Generate embeddings for text chunks
        
        Args:
            chunks_data: List of chunk dictionaries with 'content' key
            batch_size: Batch size for processing
            
        Returns:
            Updated chunks_data with 'embedding' field added
        """
        if not chunks_data:
            logger.warning("No chunks to embed")
            return chunks_data
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Generating embeddings for {len(chunks_data)} text chunks")
        logger.info(f"{'='*60}")
        
        # Extract text content
        texts = [chunk['content'] for chunk in chunks_data]
        
        # Generate embeddings
        embeddings = self.generate_embeddings_batch(
            texts, 
            batch_size=batch_size,
            show_progress=True
        )
        
        # Add embeddings to chunks
        successful = 0
        for chunk, embedding in zip(chunks_data, embeddings):
            chunk['embedding'] = embedding
            if embedding is not None:
                successful += 1
        
        logger.info(f"✓ Chunk embeddings complete: {successful}/{len(chunks_data)} successful")
        return chunks_data
    
    def embed_images(self, images_data, batch_size=DEFAULT_BATCH_SIZE):
        """
        Generate embeddings for image descriptions
        
        Args:
            images_data: List of image dictionaries with 'description' key
            batch_size: Batch size for processing
            
        Returns:
            Updated images_data with 'embedding' field added
        """
        if not images_data:
            logger.warning("No images to embed")
            return images_data
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Generating embeddings for {len(images_data)} image descriptions")
        logger.info(f"{'='*60}")
        
        # Extract descriptions
        texts = [img['description'] for img in images_data]
        
        # Generate embeddings
        embeddings = self.generate_embeddings_batch(
            texts,
            batch_size=batch_size,
            show_progress=True
        )
        
        # Add embeddings to images
        successful = 0
        for img, embedding in zip(images_data, embeddings):
            img['embedding'] = embedding
            if embedding is not None:
                successful += 1
        
        logger.info(f"✓ Image embeddings complete: {successful}/{len(images_data)} successful")
        return images_data
    
    def embed_tables(self, tables_data, batch_size=DEFAULT_BATCH_SIZE):
        """
        Generate embeddings for table summaries
        
        Args:
            tables_data: List of table dictionaries with 'summary' and 'table_markdown' keys
            batch_size: Batch size for processing
            
        Returns:
            Updated tables_data with 'embedding' field added
        """
        if not tables_data:
            logger.warning("No tables to embed")
            return tables_data
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Generating embeddings for {len(tables_data)} table summaries")
        logger.info(f"{'='*60}")
        
        # Combine summary with table content for richer embeddings
        texts = [
            f"{table['summary']}\n\n{table['table_markdown']}"
            for table in tables_data
        ]
        
        # Generate embeddings
        embeddings = self.generate_embeddings_batch(
            texts,
            batch_size=batch_size,
            show_progress=True
        )
        
        # Add embeddings to tables
        successful = 0
        for table, embedding in zip(tables_data, embeddings):
            table['embedding'] = embedding
            if embedding is not None:
                successful += 1
        
        logger.info(f"✓ Table embeddings complete: {successful}/{len(tables_data)} successful")
        return tables_data



# # ============================================
# # Example Usage
# # ============================================

# if __name__ == "__main__":
#     # Example 1: Basic usage
#     print("\n" + "="*60)
#     print("Example 1: Basic Embedding Generation")
#     print("="*60)
    
#     embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    
#     # Single text
#     text = "This is a sample document about machine learning."
#     embedding = embedder.generate_embedding(text)
#     print(f"\nSingle embedding dimension: {len(embedding)}")
#     print(f"First 5 values: {embedding[:5]}")
    
#     # Batch of texts
#     texts = [
#         "Artificial intelligence is transforming industries.",
#         "Deep learning models require large datasets.",
#         "Natural language processing enables human-computer interaction."
#     ]
#     embeddings = embedder.generate_embeddings_batch(texts, show_progress=False)
#     print(f"\nBatch embeddings: {len(embeddings)} texts embedded")