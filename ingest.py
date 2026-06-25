import os
import glob
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

# Load environment variables
load_dotenv()

DATA_DIR = "./data"
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

def load_documents(directory: str):
    """
    Recursively scans the directory and loads PDF, DOCX, and TXT files.
    """
    documents = []
    
    # Supported file extensions
    pdf_files = glob.glob(os.path.join(directory, "**/*.pdf"), recursive=True)
    docx_files = glob.glob(os.path.join(directory, "**/*.docx"), recursive=True)
    txt_files = glob.glob(os.path.join(directory, "**/*.txt"), recursive=True)
    
    print(f"Found {len(pdf_files)} PDF(s), {len(docx_files)} DOCX(s), and {len(txt_files)} TXT(s).")
    
    # Load PDFs
    for path in pdf_files:
        try:
            loader = PyPDFLoader(path)
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded: {os.path.basename(path)} ({len(docs)} pages)")
        except Exception as e:
            print(f"Error loading PDF {path}: {e}")
            
    # Load DOCX
    for path in docx_files:
        try:
            loader = Docx2txtLoader(path)
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded: {os.path.basename(path)} ({len(docs)} sections)")
        except Exception as e:
            print(f"Error loading DOCX {path}: {e}")
            
    # Load TXT
    for path in txt_files:
        try:
            loader = TextLoader(path, encoding="utf-8")
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded: {os.path.basename(path)} ({len(docs)} docs)")
        except Exception as e:
            print(f"Error loading TXT {path}: {e}")
            
    return documents

def split_documents(documents):
    """
    Splits documents into smaller chunks with semantic overlap.
    """
    # Chunk size of 1000 characters with 200 overlap to maintain context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} document pages/sections into {len(chunks)} text chunks.")
    return chunks

def initialize_pinecone():
    """
    Initializes Pinecone client and creates the index if it doesn't exist.
    """
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY environment variable is not set.")
    if not INDEX_NAME:
        raise ValueError("PINECONE_INDEX_NAME environment variable is not set.")
        
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    # Check if index already exists
    existing_indexes = [index.name for index in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"Index '{INDEX_NAME}' not found. Creating a new Serverless Pinecone index...")
        # 1536 dimensions for text-embedding-3-small and text-embedding-ada-002
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Index '{INDEX_NAME}' successfully created.")
    else:
        print(f"Index '{INDEX_NAME}' already exists.")

def ingest_data():
    """
    Main ingestion execution block.
    """
    if not os.path.exists(DATA_DIR):
        print(f"Data directory '{DATA_DIR}' does not exist. Creating it now...")
        os.makedirs(DATA_DIR)
        print(f"Please place your PDF, DOCX, or TXT documents inside the '{DATA_DIR}' folder and run this script again.")
        return
        
    print("Step 1: Loading documents...")
    documents = load_documents(DATA_DIR)
    if not documents:
        print("No documents found to ingest. Ingestion cancelled.")
        return
        
    print("\nStep 2: Splitting documents into chunks...")
    chunks = split_documents(documents)
    
    print("\nStep 3: Initializing Vector Index...")
    initialize_pinecone()
    
    print(f"\nStep 4: Generating embeddings ({EMBEDDING_MODEL}) and indexing into Pinecone...")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)
    
    # Index to Pinecone via LangChain wrapper
    vector_store = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME,
        pinecone_api_key=PINECONE_API_KEY
    )
    print("\nIngestion completed! All documents successfully embedded and indexed.")

if __name__ == "__main__":
    ingest_data()
