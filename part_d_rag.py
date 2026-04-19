"""
=============================================================
PART D: Retrieval-Augmented Generation (RAG)
=============================================================
Builds a RAG pipeline over local hospital documents:
  - hospital_policies.txt
  - medical_faqs.txt

Pipeline steps:
  1. Load documents
  2. Split into chunks  
  3. Embed chunks (convert text → numbers a computer can search)
  4. Store in FAISS vector database
  5. At query time: retrieve relevant chunks → pass to LLM

WHY RAG?
The LLM doesn't know your specific hospital's policies.
RAG gives the LLM access to your real documents at query time.
=============================================================
"""

import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv
load_dotenv()
# ── 1. Load Documents ──────────────────────────────────────
# TextLoader reads a plain text file and wraps it in LangChain's Document format.
# Each Document has .page_content (the text) and .metadata (source info).

def load_documents(data_dir: str = "data") -> list:
    """Load all .txt files from the data directory."""
    documents = []
    files = ["hospital_policies.txt", "medical_faqs.txt"]
    
    for filename in files:
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            loader = TextLoader(filepath, encoding="utf-8")
            docs = loader.load()
            # Tag each doc with its source file for citation later
            for doc in docs:
                doc.metadata["source"] = filename
            documents.extend(docs)
            print(f"  ✓ Loaded: {filename} ({len(docs)} document(s))")
        else:
            print(f"  ✗ Not found: {filepath}")
    
    return documents


# ── 2. Split into Chunks ───────────────────────────────────
# WHY chunk? LLMs have a token limit. Also, smaller chunks = more precise retrieval.
# RecursiveCharacterTextSplitter tries to split on paragraphs → sentences → words.
# chunk_overlap ensures context isn't lost at chunk boundaries.

def split_documents(documents: list) -> list:
    """Split documents into smaller, overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # max characters per chunk (~125 tokens)
        chunk_overlap=50,      # 50 chars overlap to preserve context at boundaries
        separators=["\n\n", "\n", ".", " "]  # try these split points in order
    )
    chunks = splitter.split_documents(documents)
    print(f"  ✓ Created {len(chunks)} chunks from {len(documents)} document(s)")
    return chunks


# ── 3. Create Embeddings + Vector Store ───────────────────
# Embeddings convert text into a vector (list of numbers).
# Similar texts get similar vectors → we can search by meaning, not just keywords.
# FAISS (Facebook AI Similarity Search) stores vectors and finds nearest neighbors fast.

def build_vectorstore(chunks: list, persist_path: str = "vectorstore") -> FAISS:
    """Embed chunks and store in a FAISS vector database."""
    
    # OpenAIEmbeddings uses text-embedding-ada-002 (cheap and fast)
    embeddings = OpenAIEmbeddings()
    
    print(f"  ⚙  Embedding {len(chunks)} chunks (this calls the OpenAI API)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Save to disk so we don't re-embed every time the app restarts
    vectorstore.save_local(persist_path)
    print(f"  ✓ Vector store saved to ./{persist_path}/")
    
    return vectorstore


def load_vectorstore(persist_path: str = "vectorstore") -> FAISS:
    """Load an existing FAISS vector store from disk."""
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        persist_path, 
        embeddings,
        allow_dangerous_deserialization=True  # required flag for FAISS
    )
    print(f"  ✓ Loaded existing vector store from ./{persist_path}/")
    return vectorstore


# ── 4. Build the RAG Chain ─────────────────────────────────
# RetrievalQA chains: retriever → relevant chunks → LLM → answer
# The retriever fetches the top-k most relevant chunks for any query.

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a knowledgeable healthcare administration assistant for City General Hospital.
Use the following hospital documents to answer the patient's question accurately.
If the answer is not in the documents, say "I don't have that specific information in our policy documents.
Please call reception at (555) 100-2000 for assistance."

Be concise, empathetic, and professional.

--- Hospital Documents ---
{context}
--------------------------

Patient Question: {question}

Your Answer:"""
)

def build_rag_chain(vectorstore: FAISS) -> RetrievalQA:
    """Build a RetrievalQA chain from the vector store."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    
    # retriever: given a query, find the top 3 most similar chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}         # return top 3 chunks
    )
    
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",             # "stuff" = put all retrieved chunks into the prompt
        retriever=retriever,
        chain_type_kwargs={"prompt": RAG_PROMPT},
        return_source_documents=True    # return which chunks were used
    )
    
    return rag_chain


# ── 5. Query with Sources ──────────────────────────────────
def rag_query(chain: RetrievalQA, question: str) -> dict:
    """
    Ask the RAG chain a question and return answer + sources.
    
    Returns:
        dict with 'answer' and 'sources' keys
    """
    result = chain.invoke({"query": question})
    
    # Extract source filenames from retrieved documents
    sources = list(set(
        doc.metadata.get("source", "unknown") 
        for doc in result.get("source_documents", [])
    ))
    
    return {
        "answer": result["result"],
        "sources": sources
    }


# ── Full pipeline setup function ───────────────────────────
def setup_rag_pipeline(data_dir: str = "data", persist_path: str = "vectorstore"):
    """
    Run the full RAG setup:
      load → chunk → embed → store → build chain
    Loads from disk if vector store already exists.
    """
    print("\n--- Setting Up RAG Pipeline ---")
    
    if os.path.exists(persist_path):
        vectorstore = load_vectorstore(persist_path)
    else:
        docs = load_documents(data_dir)
        chunks = split_documents(docs)
        vectorstore = build_vectorstore(chunks, persist_path)
    
    chain = build_rag_chain(vectorstore)
    print("  ✓ RAG pipeline ready!\n")
    return chain


# ── Demo ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("🏥 PART D: RAG Pipeline Demo")
    
    rag = setup_rag_pipeline()
    
    test_questions = [
        "What are the visiting hours for the ICU?",
        "What insurance plans do you accept?",
        "How do I get my test results?",
        "What should I do in a medical emergency?",
        "Can I get a prescription refill for a controlled substance tomorrow?",
    ]
    
    for question in test_questions:
        print(f"Q: {question}")
        result = rag_query(rag, question)
        print(f"A: {result['answer']}")
        print(f"📄 Sources: {', '.join(result['sources'])}")
        print("-" * 50)
