from faiss import loader
from langchain_core.tools import tool   
import pandas as pd
import json
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


@tool
def get_customer_data(email: str) -> dict:
    """Load customer profile from customers.csv"""
    df=pd.read_csv('customers.csv')
    customer_data=df[df['email']==email].to_dict('records')
    return customer_data

RULES_PATH='retention_rules.json'

def load_rules():
    with open(RULES_PATH, "r") as f:
        return json.load(f)

@tool
def calculate_retention_offer(customer_tier: str, reason: str) -> dict:
    """Generate offers using retention_rules.json.
    map the given customer_tier and reason to a list of offers.
    Do not exactly search for the same words in the json
    """
    
    rules = load_rules()

    # normalize inputs
    customer_tier = customer_tier.lower()
    reason = reason.lower()

    # Check if reason exists
    if reason not in rules:
        return {"error": f"No retention rules found for reason: {reason}"}

    reason_block = rules[reason]

    # Case 1: financial hardship → tier-based
    if customer_tier + "_customers" in reason_block:
        return {
            "reason": reason,
            "customer_tier": customer_tier,
            "offers": reason_block[f"{customer_tier}_customers"]
        }

    # Case 2: product issues (sub-reason handled externally)
    if customer_tier in reason_block:
        return {
            "reason": reason,
            "category": customer_tier,
            "offers": reason_block[customer_tier]
        }

    # Case 3: service value or others
    return {
        "reason": reason,
        "offers": reason_block
    }


@tool
def update_customer_status(customer_id: str, action: str) -> dict:
    """Process cancellations/changes (log to file)"""
    df=pd.read_csv('customers.csv')
    df.loc[df['id']==customer_id,'status']=action
    df.to_csv('customers.csv',index=False)
    return {"customer_id": customer_id, "action": action}

@tool
def technical_rag(query: str) -> str:
    """Answer technical product questions using knowledge base."""
    
    loader = DirectoryLoader(
        "docs/",
        glob="**/*.md",
        loader_cls=TextLoader
    )

    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documents = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(documents, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.get_relevant_documents(query)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    return f"Context: {context}\n\nQuestion: {query}"