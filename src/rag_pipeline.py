"""
Core RAG pipeline implementation.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import json
from datetime import datetime

# LangChain imports
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS, Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# Local imports
from .utils import config, count_tokens, setup_logging
from .ingestion import DocumentIngestion

# Set up logging
logger = logging.getLogger(__name__)

class RAGPipeline:
    """Main RAG pipeline class."""
    
    def __init__(self, load_existing: bool = True):
        """Initialize the RAG pipeline.
        
        Args:
            load_existing: Whether to load existing vector store or create new one
        """
        # Initialize components
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=config.openai_api_key,
            model=config.embedding_model
        )
        
        self.llm = ChatOpenAI(
            openai_api_key=config.openai_api_key,
            model_name=config.llm_model,
            temperature=config.temperature
        )
        
        self.ingestion = DocumentIngestion()
        self.vectorstore = None
        self.retriever = None
        self.chain = None
        
        # Load or initialize vector store
        if load_existing:
            try:
                self.load_vector_store()
            except FileNotFoundError:
                logger.warning("No existing vector store found. Please ingest documents first.")
        
        # Create RAG chain if vector store is available
        if self.vectorstore:
            self._create_rag_chain()
    
    def load_vector_store(self):
        """Load existing vector store."""
        self.vectorstore = self.ingestion.load_vector_store()
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}  # Retrieve top 5 similar chunks
        )
        logger.info("Vector store loaded and retriever configured")
    
    def ingest_documents(self, source_path: str, source_type: str = "directory") -> None:
        """Ingest documents from a source.
        
        Args:
            source_path: Path to documents or list of URLs
            source_type: Type of source ('directory' or 'urls')
        """
        logger.info(f"Starting document ingestion from {source_type}: {source_path}")
        
        if source_type == "directory":
            self.vectorstore = self.ingestion.ingest_from_directory(source_path)
        elif source_type == "urls":
            if isinstance(source_path, str):
                urls = [source_path]
            else:
                urls = source_path
            self.vectorstore = self.ingestion.ingest_from_urls(urls)
        else:
            raise ValueError(f"Unsupported source type: {source_type}")
        
        # Configure retriever
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        
        # Create RAG chain
        self._create_rag_chain()
        
        logger.info("Document ingestion completed and RAG chain configured")
    
    def _create_rag_chain(self):
        """Create the RAG chain with prompt template."""
        
        # Define the prompt template
        prompt_template = """You are a helpful AI assistant that answers questions based on the provided context. 
Use the following pieces of context to answer the question at the end. 

If you don't know the answer based on the context provided, just say that you don't have enough information to answer the question. Don't make up an answer.

Be specific and provide details when possible, but keep your answer concise and relevant to the question.

Context:
{context}

Question: {question}

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(prompt_template)
        
        # Create the RAG chain
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        logger.info("RAG chain created successfully")
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary containing answer, sources, and metadata
        """
        if not self.chain:
            raise ValueError("RAG chain not initialized. Please ingest documents first.")
        
        logger.info(f"Processing query: {question}")
        
        # Retrieve relevant documents
        retrieved_docs = self.retriever.get_relevant_documents(question)
        
        # Generate answer
        start_time = datetime.now()
        answer = self.chain.invoke(question)
        end_time = datetime.now()
        
        # Prepare response
        response = {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content[:200] + "...",  # First 200 chars
                    "metadata": doc.metadata
                }
                for doc in retrieved_docs
            ],
            "metadata": {
                "num_sources": len(retrieved_docs),
                "response_time_seconds": (end_time - start_time).total_seconds(),
                "timestamp": datetime.now().isoformat(),
                "model": config.llm_model,
                "embedding_model": config.embedding_model
            }
        }
        
        logger.info(f"Query processed in {response['metadata']['response_time_seconds']:.2f} seconds")
        
        return response
    
    def query_with_scores(self, question: str, k: int = 5) -> Dict[str, Any]:
        """Query with similarity scores for retrieved documents.
        
        Args:
            question: The question to ask
            k: Number of documents to retrieve
            
        Returns:
            Dictionary containing answer, sources with scores, and metadata
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Please ingest documents first.")
        
        logger.info(f"Processing query with scores: {question}")
        
        # Retrieve documents with scores
        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=k)
        
        # Extract documents for answer generation
        docs = [doc for doc, score in docs_with_scores]
        
        # Generate answer using retrieved documents
        context = "\n\n".join(doc.page_content for doc in docs)
        
        prompt_template = """You are a helpful AI assistant that answers questions based on the provided context. 
Use the following pieces of context to answer the question at the end. 

If you don't know the answer based on the context provided, just say that you don't have enough information to answer the question. Don't make up an answer.

Context:
{context}

Question: {question}

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(prompt_template)
        formatted_prompt = prompt.format(context=context, question=question)
        
        start_time = datetime.now()
        answer = self.llm.invoke(formatted_prompt).content
        end_time = datetime.now()
        
        # Prepare response with scores
        response = {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content[:200] + "...",
                    "metadata": doc.metadata,
                    "similarity_score": float(score)
                }
                for doc, score in docs_with_scores
            ],
            "metadata": {
                "num_sources": len(docs_with_scores),
                "response_time_seconds": (end_time - start_time).total_seconds(),
                "timestamp": datetime.now().isoformat(),
                "model": config.llm_model,
                "embedding_model": config.embedding_model
            }
        }
        
        logger.info(f"Query with scores processed in {response['metadata']['response_time_seconds']:.2f} seconds")
        
        return response
    
    def get_similar_documents(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Get similar documents without generating an answer.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of similar documents with metadata
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Please ingest documents first.")
        
        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": float(score)
            }
            for doc, score in docs_with_scores
        ]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store.
        
        Returns:
            Dictionary containing vector store statistics
        """
        if not self.vectorstore:
            return {"error": "Vector store not initialized"}
        
        stats = {
            "vector_store_type": config.vector_store_type,
            "embedding_model": config.embedding_model,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap
        }
        
        # Try to get document count
        try:
            if hasattr(self.vectorstore, 'index') and hasattr(self.vectorstore.index, 'ntotal'):
                # FAISS
                stats["num_vectors"] = self.vectorstore.index.ntotal
            elif hasattr(self.vectorstore, '_collection'):
                # Chroma
                stats["num_vectors"] = self.vectorstore._collection.count()
            else:
                stats["num_vectors"] = "Unknown"
        except Exception as e:
            logger.warning(f"Could not get vector count: {e}")
            stats["num_vectors"] = "Unknown"
        
        return stats
    
    def save_conversation(self, conversation: List[Dict[str, Any]], filename: str = None) -> str:
        """Save conversation history to file.
        
        Args:
            conversation: List of query-response dictionaries
            filename: Optional filename, auto-generated if not provided
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"conversation_{timestamp}.json"
        
        filepath = os.path.join(config.vector_store_path, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(conversation, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Conversation saved to {filepath}")
        return filepath

class RAGEvaluator:
    """Class for evaluating RAG performance."""
    
    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag = rag_pipeline
    
    def evaluate_retrieval(self, test_queries: List[str], k: int = 5) -> Dict[str, Any]:
        """Evaluate retrieval performance.
        
        Args:
            test_queries: List of test questions
            k: Number of documents to retrieve per query
            
        Returns:
            Evaluation metrics
        """
        results = []
        
        for query in test_queries:
            docs = self.rag.get_similar_documents(query, k=k)
            
            # Calculate metrics
            avg_score = sum(doc["similarity_score"] for doc in docs) / len(docs) if docs else 0
            min_score = min(doc["similarity_score"] for doc in docs) if docs else 0
            max_score = max(doc["similarity_score"] for doc in docs) if docs else 0
            
            results.append({
                "query": query,
                "num_retrieved": len(docs),
                "avg_similarity": avg_score,
                "min_similarity": min_score,
                "max_similarity": max_score,
                "sources": [doc["metadata"].get("source", "Unknown") for doc in docs]
            })
        
        # Overall metrics
        all_scores = [score for result in results for doc in result["sources"] if "similarity_score" in doc]
        
        evaluation = {
            "num_queries": len(test_queries),
            "avg_documents_retrieved": sum(r["num_retrieved"] for r in results) / len(results),
            "overall_avg_similarity": sum(r["avg_similarity"] for r in results) / len(results),
            "detailed_results": results
        }
        
        return evaluation

# Initialize logging when module is imported
setup_logging(config.log_level)