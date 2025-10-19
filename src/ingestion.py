"""
Document ingestion and processing module for the RAG system.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

# Document processing imports
import PyPDF2
from docx import Document
from bs4 import BeautifulSoup
import requests

# LangChain imports
from langchain.schema import Document as LangChainDocument
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS, Chroma

# Local imports
from .utils import config, ensure_directory, get_file_extension, sanitize_filename, setup_logging

# Set up logging
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles document loading and processing."""
    
    def __init__(self):
        self.supported_extensions = {'.pdf', '.txt', '.docx', '.md', '.html'}
        
    def load_document(self, file_path: str) -> Optional[str]:
        """Load content from a single document."""
        try:
            file_path = Path(file_path)
            extension = file_path.suffix.lower()
            
            if extension not in self.supported_extensions:
                logger.warning(f"Unsupported file type: {extension}")
                return None
            
            if extension == '.pdf':
                return self._load_pdf(file_path)
            elif extension == '.txt' or extension == '.md':
                return self._load_text(file_path)
            elif extension == '.docx':
                return self._load_docx(file_path)
            elif extension == '.html':
                return self._load_html(file_path)
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            return None
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load content from PDF file."""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    
    def _load_text(self, file_path: Path) -> str:
        """Load content from text file."""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read().strip()
    
    def _load_docx(self, file_path: Path) -> str:
        """Load content from Word document."""
        doc = Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()
    
    def _load_html(self, file_path: Path) -> str:
        """Load content from HTML file."""
        with open(file_path, 'r', encoding='utf-8') as file:
            soup = BeautifulSoup(file.read(), 'html.parser')
            return soup.get_text().strip()
    
    def load_from_directory(self, directory_path: str) -> List[LangChainDocument]:
        """Load all supported documents from a directory."""
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.error(f"Directory does not exist: {directory_path}")
            return documents
        
        for file_path in directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                content = self.load_document(file_path)
                if content:
                    doc = LangChainDocument(
                        page_content=content,
                        metadata={
                            "source": str(file_path),
                            "filename": file_path.name,
                            "file_type": file_path.suffix.lower(),
                            "file_size": file_path.stat().st_size
                        }
                    )
                    documents.append(doc)
                    logger.info(f"Loaded document: {file_path.name}")
        
        logger.info(f"Loaded {len(documents)} documents from {directory_path}")
        return documents

class WebScraper:
    """Handles web scraping for online content."""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def scrape_url(self, url: str) -> Optional[LangChainDocument]:
        """Scrape content from a single URL."""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else "No Title"
            
            # Extract main content
            content = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in content.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            content = '\n'.join(chunk for chunk in chunks if chunk)
            
            doc = LangChainDocument(
                page_content=content,
                metadata={
                    "source": url,
                    "title": title_text,
                    "url": url,
                    "content_type": "web_page"
                }
            )
            
            logger.info(f"Scraped content from: {url}")
            return doc
            
        except Exception as e:
            logger.error(f"Error scraping URL {url}: {e}")
            return None

class DocumentIngestion:
    """Main class for document ingestion and vector store creation."""
    
    def __init__(self):
        self.processor = DocumentProcessor()
        self.scraper = WebScraper()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=config.openai_api_key,
            model=config.embedding_model
        )
        
        # Ensure vector store directory exists
        ensure_directory(config.vector_store_path)
    
    def process_documents(self, documents: List[LangChainDocument]) -> List[LangChainDocument]:
        """Split documents into chunks."""
        if not documents:
            logger.warning("No documents to process")
            return []
        
        logger.info(f"Processing {len(documents)} documents...")
        
        # Split documents into chunks
        chunks = []
        for doc in documents:
            doc_chunks = self.text_splitter.split_documents([doc])
            chunks.extend(doc_chunks)
        
        logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    
    def create_vector_store(self, documents: List[LangChainDocument]) -> Any:
        """Create and save vector store from documents."""
        if not documents:
            raise ValueError("No documents provided for vector store creation")
        
        # Process documents into chunks
        chunks = self.process_documents(documents)
        
        if not chunks:
            raise ValueError("No chunks created from documents")
        
        logger.info(f"Creating vector store with {len(chunks)} chunks...")
        
        if config.vector_store_type.lower() == "faiss":
            vectorstore = FAISS.from_documents(chunks, self.embeddings)
            
            # Save FAISS index
            vectorstore.save_local(config.vector_store_path)
            logger.info(f"FAISS vector store saved to {config.vector_store_path}")
            
        elif config.vector_store_type.lower() == "chroma":
            persist_directory = os.path.join(config.vector_store_path, "chroma")
            ensure_directory(persist_directory)
            
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=persist_directory
            )
            vectorstore.persist()
            logger.info(f"Chroma vector store saved to {persist_directory}")
        
        else:
            raise ValueError(f"Unsupported vector store type: {config.vector_store_type}")
        
        # Save metadata
        metadata = {
            "num_documents": len(documents),
            "num_chunks": len(chunks),
            "vector_store_type": config.vector_store_type,
            "embedding_model": config.embedding_model,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap
        }
        
        metadata_path = os.path.join(config.vector_store_path, "metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Vector store creation completed successfully")
        return vectorstore
    
    def load_vector_store(self) -> Any:
        """Load existing vector store."""
        if config.vector_store_type.lower() == "faiss":
            if not os.path.exists(os.path.join(config.vector_store_path, "index.faiss")):
                raise FileNotFoundError("FAISS vector store not found")
            
            vectorstore = FAISS.load_local(
                config.vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info("FAISS vector store loaded successfully")
            
        elif config.vector_store_type.lower() == "chroma":
            persist_directory = os.path.join(config.vector_store_path, "chroma")
            if not os.path.exists(persist_directory):
                raise FileNotFoundError("Chroma vector store not found")
            
            vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=self.embeddings
            )
            logger.info("Chroma vector store loaded successfully")
        
        else:
            raise ValueError(f"Unsupported vector store type: {config.vector_store_type}")
        
        return vectorstore
    
    def ingest_from_directory(self, directory_path: str) -> Any:
        """Complete ingestion pipeline from directory."""
        logger.info(f"Starting ingestion from directory: {directory_path}")
        
        # Load documents
        documents = self.processor.load_from_directory(directory_path)
        
        if not documents:
            raise ValueError(f"No documents found in directory: {directory_path}")
        
        # Create vector store
        vectorstore = self.create_vector_store(documents)
        
        logger.info("Document ingestion completed successfully")
        return vectorstore
    
    def ingest_from_urls(self, urls: List[str]) -> Any:
        """Complete ingestion pipeline from URLs."""
        logger.info(f"Starting ingestion from {len(urls)} URLs")
        
        # Scrape documents
        documents = []
        for url in urls:
            doc = self.scraper.scrape_url(url)
            if doc:
                documents.append(doc)
        
        if not documents:
            raise ValueError("No documents successfully scraped from URLs")
        
        # Create vector store
        vectorstore = self.create_vector_store(documents)
        
        logger.info("URL ingestion completed successfully")
        return vectorstore

# Initialize logging when module is imported
setup_logging(config.log_level)