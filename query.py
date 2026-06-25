import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.cohere_rerank import CohereRerank
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory

# Load environment variables
load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

class RAGPipeline:
    def __init__(self):
        # Validate critical API keys
        self._validate_env()
        
        # Initialize Embeddings model
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL, 
            openai_api_key=OPENAI_API_KEY
        )
        
        # Load Vector Store
        print("Connecting to Pinecone Vector Index...")
        self.vector_store = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=self.embeddings,
            pinecone_api_key=PINECONE_API_KEY
        )
        
        # Create Retrieval Pipeline
        self.retriever = self._setup_retrieval_pipeline()
        
        # Setup Conversational Agent with Memory
        self.qa_chain = self._setup_qa_chain()

    def _validate_env(self):
        """
        Validates the configuration environment variables.
        """
        missing = []
        if not OPENAI_API_KEY:
            missing.append("OPENAI_API_KEY")
        if not PINECONE_API_KEY:
            missing.append("PINECONE_API_KEY")
        if not INDEX_NAME:
            missing.append("PINECONE_INDEX_NAME")
        if not COHERE_API_KEY:
            missing.append("COHERE_API_KEY")
            
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    def _setup_retrieval_pipeline(self):
        """
        Sets up search retrieval and integrates the Cohere Re-ranker.
        Retrieves top 15 matches, then narrows down to top 4 using Cohere.
        """
        # Base vector retriever (fetches 15 candidates)
        base_retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 15}
        )
        
        print("Initializing Cohere Re-ranker...")
        # Re-ranker compressor
        compressor = CohereRerank(
            cohere_api_key=COHERE_API_KEY, 
            model="rerank-english-v3.0", 
            top_n=4
        )
        
        # Create compressed retriever combining search + ranking
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor, 
            base_retriever=base_retriever
        )
        return compression_retriever

    def _setup_qa_chain(self):
        """
        Sets up the Conversational QA Chain with memory.
        """
        # Initialize LLM
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0.0, # low temperature for high factual accuracy
            openai_api_key=OPENAI_API_KEY
        )
        
        # Memory buffer (keeps window of last 5 turns of conversation)
        memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            output_key="answer",
            return_messages=True,
            k=5
        )
        
        # Create and return conversational retrieval chain
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=self.retriever,
            memory=memory,
            return_source_documents=True
        )
        return qa_chain

    def ask(self, question: str) -> dict:
        """
        Submits query to QA pipeline. Returns dictionary containing
        the answer and source documents.
        """
        response = self.qa_chain.invoke({"question": question})
        return {
            "answer": response["answer"],
            "sources": response["source_documents"]
        }
