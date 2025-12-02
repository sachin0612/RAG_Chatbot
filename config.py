import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Database Configuration
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "database": os.getenv("DB_NAME", "mydatabase"),
    "user": os.getenv("DB_USER", "myuser"),
    "password": os.getenv("DB_PASSWORD", "mypassword")
}

# Model Configuration
VISION_MODEL = "qwen/qwen3-32b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  
EMBEDDING_DIMENSION = 384

# Document Processing
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
IMAGE_RESOLUTION_SCALE = 2.0

# Storage Paths
BASE_DIR = Path(__file__).parent
IMAGES_BASE_DIR = BASE_DIR / "stored_images"
DOCUMENTS_DIR = BASE_DIR / "documents"
OUTPUT_DIR = BASE_DIR / "output"

# Create directories
IMAGES_BASE_DIR.mkdir(exist_ok=True)
DOCUMENTS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Processing Settings
BATCH_SIZE = 8
API_DELAY = 0.5  # Delay between API calls (seconds)