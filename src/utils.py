"""
Utility functions for the RAG system.
"""

import os
import logging
from typing import List, Optional
from pathlib import Path
import tiktoken
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def setup_logging(level: str = "INFO") -> None:
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('rag_system.log'),
            logging.StreamHandler()
        ]
    )

def get_env_variable(key: str, default: Optional[str] = None) -> str:
    """Get environment variable with optional default."""
    value = os.getenv(key, default)
    if value is None:
        raise ValueError(f"Environment variable {key} is required but not set")
    return value

def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens in text using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except KeyError:
        # Fallback for unknown models
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

def ensure_directory(path: str) -> None:
    """Ensure directory exists, create if it doesn't."""
    Path(path).mkdir(parents=True, exist_ok=True)

def get_file_extension(filename: str) -> str:
    """Get file extension in lowercase."""
    return Path(filename).suffix.lower()

def validate_api_key(api_key: str) -> bool:
    """Validate API key format (basic check)."""
    if not api_key or api_key == "your_openai_api_key_here":
        return False
    return len(api_key) > 20  # Basic length check

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to end on a sentence boundary
        if end < len(text):
            sentence_end = text.rfind('.', start, end)
            if sentence_end > start + chunk_size // 2:
                end = sentence_end + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - chunk_overlap
        if start >= len(text):
            break
    
    return chunks

def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe storage."""
    import re
    # Remove or replace invalid characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Remove multiple underscores
    sanitized = re.sub(r'_+', '_', sanitized)
    return sanitized.strip('_')

class Config:
    """Configuration class for RAG system."""
    
    def __init__(self):
        self.openai_api_key = get_env_variable("OPENAI_API_KEY")
        self.vector_store_type = os.getenv("VECTOR_STORE_TYPE", "faiss")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
        self.llm_model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
        self.temperature = float(os.getenv("TEMPERATURE", "0.1"))
        self.data_path = os.getenv("DATA_PATH", "./data")
        self.vector_store_path = os.getenv("VECTOR_STORE_PATH", "./vector_store")
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        
        # Validate configuration
        self._validate()
    
    def _validate(self):
        """Validate configuration values."""
        if not validate_api_key(self.openai_api_key):
            raise ValueError("Invalid or missing OpenAI API key")
        
        if self.vector_store_type not in ["faiss", "chroma"]:
            raise ValueError("Vector store type must be 'faiss' or 'chroma'")
        
        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be less than chunk size")
        
        if not (0 <= self.temperature <= 2):
            raise ValueError("Temperature must be between 0 and 2")

# Global config instance
config = Config()