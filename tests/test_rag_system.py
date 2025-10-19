"""
Basic tests for the RAG system components.
"""

import unittest
import os
import sys
from unittest.mock import Mock, patch

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import Config, chunk_text, sanitize_filename, count_tokens
from ingestion import DocumentProcessor
from rag_pipeline import RAGPipeline


class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def test_chunk_text(self):
        """Test text chunking functionality."""
        text = "This is a test. " * 100  # Create long text
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=10)
        
        self.assertGreater(len(chunks), 1)
        self.assertLessEqual(len(chunks[0]), 60)  # Allow some variance
    
    def test_sanitize_filename(self):
        """Test filename sanitization."""
        dirty_filename = "test<>file?.txt"
        clean_filename = sanitize_filename(dirty_filename)
        
        self.assertNotIn('<', clean_filename)
        self.assertNotIn('>', clean_filename)
        self.assertNotIn('?', clean_filename)
    
    def test_count_tokens(self):
        """Test token counting."""
        text = "This is a test sentence."
        token_count = count_tokens(text)
        
        self.assertIsInstance(token_count, int)
        self.assertGreater(token_count, 0)


class TestDocumentProcessor(unittest.TestCase):
    """Test document processing functionality."""
    
    def setUp(self):
        self.processor = DocumentProcessor()
    
    def test_supported_extensions(self):
        """Test that supported extensions are defined."""
        self.assertIn('.pdf', self.processor.supported_extensions)
        self.assertIn('.txt', self.processor.supported_extensions)
        self.assertIn('.docx', self.processor.supported_extensions)
    
    def test_load_text_content(self):
        """Test loading text content."""
        # Create a temporary text file
        test_content = "This is test content."
        test_file = "test_temp.txt"
        
        try:
            with open(test_file, 'w') as f:
                f.write(test_content)
            
            content = self.processor._load_text(test_file)
            self.assertEqual(content, test_content)
        
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)


class TestRAGPipeline(unittest.TestCase):
    """Test RAG pipeline functionality."""
    
    @patch('src.rag_pipeline.OpenAIEmbeddings')
    @patch('src.rag_pipeline.ChatOpenAI')
    def test_pipeline_initialization(self, mock_llm, mock_embeddings):
        """Test RAG pipeline initialization."""
        # Mock the components
        mock_embeddings.return_value = Mock()
        mock_llm.return_value = Mock()
        
        with patch('src.rag_pipeline.config') as mock_config:
            mock_config.openai_api_key = "test_key"
            mock_config.embedding_model = "test_model"
            mock_config.llm_model = "test_llm"
            mock_config.temperature = 0.1
            
            pipeline = RAGPipeline(load_existing=False)
            
            self.assertIsNotNone(pipeline.embeddings)
            self.assertIsNotNone(pipeline.llm)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def test_config_loading(self):
        """Test that configuration can be loaded."""
        # This test assumes environment variables are set correctly
        # In a real test environment, you might mock these
        try:
            config = Config()
            self.assertIsInstance(config.chunk_size, int)
            self.assertIsInstance(config.chunk_overlap, int)
            self.assertIn(config.vector_store_type, ['faiss', 'chroma'])
        except ValueError:
            # Expected if environment is not properly configured
            pass


if __name__ == '__main__':
    # Set up test environment
    os.environ.setdefault('OPENAI_API_KEY', 'test_key_for_testing')
    os.environ.setdefault('VECTOR_STORE_TYPE', 'faiss')
    os.environ.setdefault('CHUNK_SIZE', '1000')
    os.environ.setdefault('CHUNK_OVERLAP', '200')
    
    unittest.main()