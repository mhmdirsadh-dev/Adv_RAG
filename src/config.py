# src/config.py

from pathlib import Path

# --- Project Root ---
# Defines the absolute path to the project root
PROJECT_ROOT = Path(__file__).parent.parent


# --- Data Paths ---
# Path to the directory containing input documents
DATA_PATH = PROJECT_ROOT / "data"

# Path to the directory where extracted images will be stored
IMAGE_STORE_PATH = PROJECT_ROOT / "image_store"

# Path to the directory where the Chroma vector database will be stored
VECTOR_STORE_PATH = PROJECT_ROOT / "vector_store"


# --- Model Configuration ---
# Name of the multimodal LLM to use via Ollama
OLLAMA_MODEL = "qwen2.5vl:latest"

# Name of the sentence transformer model to use for embeddings
# This model is specifically chosen for its ability to handle both text and images (CLIP-based).
EMBEDDING_MODEL = str(PROJECT_ROOT / "models" / "clip-ViT-B-32")


# --- RAG Configuration ---
# Parameters for text chunking
CHUNK_SIZE = 1000  # Size of each text chunk in characters
CHUNK_OVERLAP = 200  # Number of characters to overlap between chunks

# --- Retriever Configuration ---
# Number of documents to fetch initially from the vector store
TOP_K_INITIAL_FETCH = 40
# Number of documents to pass to the LLM after re-ranking
TOP_K_FINAL = 4
