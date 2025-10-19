"""
Command-line interface for the RAG system.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# Local imports
try:
    from .rag_pipeline import RAGPipeline, RAGEvaluator
    from .utils import config, setup_logging
except ImportError:
    # Fallback for when run as script
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.rag_pipeline import RAGPipeline, RAGEvaluator
    from src.utils import config, setup_logging

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description="RAG System Command Line Interface")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into vector store")
    ingest_parser.add_argument("source", help="Path to directory or URL")
    ingest_parser.add_argument("--type", choices=["directory", "url"], default="directory",
                              help="Type of source (default: directory)")
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument("question", help="Question to ask")
    query_parser.add_argument("--with-scores", action="store_true",
                             help="Include similarity scores in output")
    query_parser.add_argument("--save", help="Save response to file")
    
    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Start interactive session")
    
    # Search command
    search_parser = subparsers.add_parser("search", help="Search for similar documents")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--k", type=int, default=5, help="Number of documents to retrieve")
    
    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show vector store statistics")
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate system performance")
    evaluate_parser.add_argument("queries_file", help="JSON file with test queries")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Set up logging
    setup_logging(config.log_level)
    
    try:
        if args.command == "ingest":
            handle_ingest(args)
        elif args.command == "query":
            handle_query(args)
        elif args.command == "interactive":
            handle_interactive()
        elif args.command == "search":
            handle_search(args)
        elif args.command == "stats":
            handle_stats()
        elif args.command == "evaluate":
            handle_evaluate(args)
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

def handle_ingest(args):
    """Handle document ingestion."""
    print(f"Ingesting documents from {args.source} (type: {args.type})...")
    
    rag = RAGPipeline(load_existing=False)
    
    if args.type == "directory":
        if not Path(args.source).exists():
            print(f"Error: Directory {args.source} does not exist")
            sys.exit(1)
        rag.ingest_documents(args.source, "directory")
    elif args.type == "url":
        rag.ingest_documents([args.source], "urls")
    
    print("✅ Document ingestion completed successfully!")
    
    # Show stats
    stats = rag.get_stats()
    print(f"📊 Vector store statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

def handle_query(args):
    """Handle single query."""
    rag = RAGPipeline()
    
    if args.with_scores:
        response = rag.query_with_scores(args.question)
    else:
        response = rag.query(args.question)
    
    print(f"❓ Question: {response['question']}")
    print(f"🤖 Answer: {response['answer']}")
    print(f"\n📚 Sources ({response['metadata']['num_sources']}):")
    
    for i, source in enumerate(response['sources'], 1):
        print(f"\n  {i}. {source['content']}")
        if 'similarity_score' in source:
            print(f"     Similarity: {source['similarity_score']:.4f}")
        print(f"     Source: {source['metadata'].get('source', 'Unknown')}")
    
    print(f"\n⏱️  Response time: {response['metadata']['response_time_seconds']:.2f}s")
    
    if args.save:
        with open(args.save, 'w', encoding='utf-8') as f:
            json.dump(response, f, indent=2, ensure_ascii=False)
        print(f"💾 Response saved to {args.save}")

def handle_interactive():
    """Handle interactive session."""
    print("🤖 RAG System Interactive Mode")
    print("Type 'quit', 'exit', or 'q' to exit")
    print("Type 'stats' to show statistics")
    print("Type 'help' for more commands")
    print("-" * 50)
    
    rag = RAGPipeline()
    conversation = []
    
    while True:
        try:
            question = input("\n❓ Ask a question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                break
            elif question.lower() == 'stats':
                stats = rag.get_stats()
                print("\n📊 Vector store statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
                continue
            elif question.lower() == 'help':
                print("\n📋 Available commands:")
                print("  - Ask any question about your documents")
                print("  - 'stats' - Show vector store statistics")
                print("  - 'save' - Save conversation history")
                print("  - 'quit'/'exit'/'q' - Exit interactive mode")
                continue
            elif question.lower() == 'save':
                if conversation:
                    filepath = rag.save_conversation(conversation)
                    print(f"💾 Conversation saved to {filepath}")
                else:
                    print("No conversation to save yet.")
                continue
            elif not question:
                continue
            
            response = rag.query(question)
            
            print(f"\n🤖 {response['answer']}")
            print(f"\n📚 Sources: {response['metadata']['num_sources']} documents")
            print(f"⏱️  Response time: {response['metadata']['response_time_seconds']:.2f}s")
            
            # Add to conversation
            conversation.append({
                "question": question,
                "answer": response['answer'],
                "timestamp": response['metadata']['timestamp']
            })
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")

def handle_search(args):
    """Handle document search."""
    rag = RAGPipeline()
    docs = rag.get_similar_documents(args.query, args.k)
    
    print(f"🔍 Search results for: '{args.query}'")
    print(f"📄 Found {len(docs)} similar documents:")
    
    for i, doc in enumerate(docs, 1):
        print(f"\n{i}. Score: {doc['similarity_score']:.4f}")
        print(f"   Source: {doc['metadata'].get('source', 'Unknown')}")
        print(f"   Content: {doc['content'][:200]}...")

def handle_stats():
    """Handle statistics display."""
    rag = RAGPipeline()
    stats = rag.get_stats()
    
    print("📊 RAG System Statistics")
    print("-" * 30)
    for key, value in stats.items():
        print(f"{key.replace('_', ' ').title()}: {value}")

def handle_evaluate(args):
    """Handle system evaluation."""
    if not Path(args.queries_file).exists():
        print(f"Error: Queries file {args.queries_file} does not exist")
        sys.exit(1)
    
    with open(args.queries_file, 'r', encoding='utf-8') as f:
        test_queries = json.load(f)
    
    if not isinstance(test_queries, list):
        print("Error: Queries file must contain a JSON array of strings")
        sys.exit(1)
    
    rag = RAGPipeline()
    evaluator = RAGEvaluator(rag)
    
    print(f"🔍 Evaluating system with {len(test_queries)} queries...")
    
    results = evaluator.evaluate_retrieval(test_queries)
    
    print(f"\n📊 Evaluation Results:")
    print(f"  Number of queries: {results['num_queries']}")
    print(f"  Average documents retrieved: {results['avg_documents_retrieved']:.2f}")
    print(f"  Overall average similarity: {results['overall_avg_similarity']:.4f}")
    
    # Save detailed results
    output_file = args.queries_file.replace('.json', '_evaluation.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Detailed results saved to {output_file}")

if __name__ == "__main__":
    main()