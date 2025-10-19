"""RAG System package initialization."""

from .rag_pipeline import RAGPipeline, RAGEvaluator
from .ingestion import DocumentIngestion, DocumentProcessor, WebScraper
from .utils import Config, config

__version__ = "1.0.0"
__author__ = "Agentic AI Developer"

__all__ = [
    "RAGPipeline",
    "RAGEvaluator", 
    "DocumentIngestion",
    "DocumentProcessor",
    "WebScraper",
    "Config",
    "config"
]