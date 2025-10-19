# RAG System

A Retrieval-Augmented Generation (RAG) system built with LangChain for the Agentic AI Developer Certification Program.

## Overview

This project implements a question-answering assistant that retrieves answers from a custom knowledge base using RAG techniques. The system combines document retrieval with language model generation to provide accurate, contextual responses.

## Features

- Document ingestion and processing
- Vector-based similarity search using FAISS or Chroma
- LangChain-powered RAG pipeline
- Interactive CLI and notebook interfaces
- Configurable embedding and language models

## Project Structure

```
Rag-system/
├── data/                   # Raw documents and datasets
├── src/                    # Source code
│   ├── ingestion.py       # Document loading and processing
│   ├── rag_pipeline.py    # Core RAG implementation
│   ├── utils.py           # Utility functions
│   └── cli.py             # Command-line interface
├── notebooks/             # Jupyter notebooks for development and testing
├── vector_store/          # Stored vector embeddings
├── tests/                 # Unit tests
├── docs/                  # Additional documentation
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variables template
└── README.md             # This file
```

## Setup Instructions

### 1. Clone and Navigate
```bash
cd Rag-system
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

### 5. Prepare Your Data
Place your documents in the `data/` folder. Supported formats:
- PDF files
- Text files
- Word documents
- Web pages (via scraping)

## Usage

### Command Line Interface
```bash
python src/cli.py
```

### Jupyter Notebook
```bash
jupyter notebook notebooks/rag_demo.ipynb
```

### Programmatic Usage
```python
from src.rag_pipeline import RAGPipeline

# Initialize the pipeline
rag = RAGPipeline()

# Ask a question
response = rag.query("What is retrieval-augmented generation?")
print(response)
```

## Example Queries

- "What are the main concepts covered in this document?"
- "How does retrieval-augmented generation work?"
- "What are the limitations mentioned in the research?"

## Configuration

Key configuration options in `.env`:

- `OPENAI_API_KEY`: Your OpenAI API key
- `VECTOR_STORE_TYPE`: Choose between 'faiss' or 'chroma'
- `CHUNK_SIZE`: Size of document chunks (default: 1000)
- `EMBEDDING_MODEL`: Embedding model to use
- `LLM_MODEL`: Language model for generation

## Testing

Run the test suite:
```bash
pytest tests/
```

## Contributing

This project is part of the Agentic AI Developer Certification Program. See the project requirements for specific implementation guidelines.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research or project, please cite:

```bibtex
@misc{rag-system-2025,
  title={RAG-Based Question Answering Assistant: A LangChain Implementation},
  author={Your Name},
  year={2025},
  publisher={GitHub},
  url={https://github.com/yourusername/rag-system}
}
```

## Acknowledgments

- Agentic AI Developer Certification Program
- LangChain framework
- OpenAI for language models and embeddings
- FAISS and Chroma communities