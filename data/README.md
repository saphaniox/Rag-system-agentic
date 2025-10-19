# Sample Documents for RAG System Testing

This directory contains sample documents that can be used to test the RAG system.

## Available Documents

### 1. AI and Machine Learning Basics
- **ai_fundamentals.txt**: Overview of artificial intelligence concepts
- **machine_learning_intro.txt**: Introduction to machine learning
- **deep_learning_overview.txt**: Deep learning fundamentals

### 2. LangChain Documentation
- **langchain_basics.md**: Basic LangChain concepts and usage
- **langchain_chains.md**: Working with LangChain chains
- **langchain_agents.md**: Understanding LangChain agents

### 3. Vector Database Information
- **vector_databases.txt**: Overview of vector database technologies
- **faiss_guide.md**: Guide to using FAISS
- **chroma_tutorial.md**: Chroma database tutorial

## Usage

To use these documents with the RAG system:

1. Place documents in this directory
2. Run the ingestion pipeline:
   ```bash
   python src/cli.py ingest data/ --type directory
   ```

3. Query the system:
   ```bash
   python src/cli.py query "What is machine learning?"
   ```

## Document Format Guidelines

- Use clear, informative titles
- Include relevant metadata
- Keep documents focused on specific topics
- Use proper formatting (headings, paragraphs, lists)
- Ensure content is factual and well-structured

## Adding Your Own Documents

You can add your own documents to this directory. Supported formats:
- Text files (.txt)
- Markdown files (.md)
- PDF files (.pdf)
- Word documents (.docx)
- HTML files (.html)

The system will automatically process all supported file types when you run the ingestion command.