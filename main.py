import os
import sys
from dotenv import load_dotenv

# Ensure the script directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

def print_banner():
    print("=" * 60)
    print("      AI DOCUMENT ASSISTANT - RAG CHATBOT PIPELINE")
    print("=" * 60)

def run_ingestion():
    print("\n--- Starting Ingestion Pipeline ---")
    try:
        from ingest import ingest_data
        ingest_data()
    except Exception as e:
        print(f"\n[ERROR] Ingestion failed: {e}")

def run_chat():
    print("\n--- Initializing Chat Pipeline ---")
    try:
        from query import RAGPipeline
        pipeline = RAGPipeline()
        print("\nChatbot Ready! Type 'exit' or 'quit' to close the program.")
        print("-" * 60)
        
        while True:
            try:
                question = input("\nYou: ").strip()
                if not question:
                    continue
                if question.lower() in ["exit", "quit"]:
                    print("\nGoodbye!")
                    break
                
                print("\nAssistant is searching documents and thinking...")
                response = pipeline.ask(question)
                
                print("\nAssistant:")
                print(response["answer"])
                
                # Print Source Attributions
                if response["sources"]:
                    print("\n" + "." * 40)
                    print("SOURCES / ATTRIBUTIONS:")
                    seen_sources = set()
                    for idx, doc in enumerate(response["sources"]):
                        source_name = doc.metadata.get("source", "Unknown Source")
                        page = doc.metadata.get("page", None)
                        page_str = f" (Page {page + 1})" if page is not None else ""
                        
                        # Short preview of the chunk
                        preview = doc.page_content[:150].replace('\n', ' ').strip() + "..."
                        
                        # Avoid printing the exact same source duplicate text chunks
                        source_id = f"{source_name}_{page}"
                        if source_id not in seen_sources:
                            seen_sources.add(source_id)
                            print(f"[{idx+1}] {os.path.basename(source_name)}{page_str}")
                            print(f"    Excerpt: \"{preview}\"")
                    print("." * 40)
                else:
                    print("\n[No source documents were retrieved for this query]")
                    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"\n[ERROR] Chat error: {e}")
                
    except Exception as e:
        print(f"\n[ERROR] Initialization failed: {e}")

def main():
    print_banner()
    
    # Check if .env is missing and .env.example exists to warn the user
    if not os.path.exists(".env") and os.path.exists(".env.example"):
        print("[WARNING] .env file not found. Copying .env.example to .env...")
        try:
            import shutil
            shutil.copy(".env.example", ".env")
            print("[INFO] Created .env from template. Please update it with your API keys!")
        except Exception as e:
            print(f"[ERROR] Could not create .env file: {e}")

    print("\nPlease choose an option:")
    print("1. Run Document Ingestion (Embed and index documents from ./data)")
    print("2. Start Interactive Chat Loop")
    print("3. Exit")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        run_ingestion()
    elif choice == "2":
        run_chat()
    elif choice == "3":
        print("\nGoodbye!")
    else:
        print("\nInvalid choice. Exiting.")

if __name__ == "__main__":
    main()
