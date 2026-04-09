

import os
import json
import chromadb
from chromadb.utils import embedding_functions

# Initialize a Persistent Chroma client (stores data in a local folder)
DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
client = chromadb.PersistentClient(path=DB_PATH)

# We use SentenceTransformers for the embedding function.
# all-MiniLM-L6-v2 is a lightweight and performant model for text similarity.
try:
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
except Exception as e:
    # Fallback to default if sentence-transformers isn't loaded right away
    embedding_fn = chromadb.utils.embedding_functions.DefaultEmbeddingFunction()

# Create or get the collection to store AI conversations
collection = client.get_or_create_collection(
    name="conversations",
    embedding_function=embedding_fn
)

def store_memory(user_text: str, intent: str, entities: dict, response: str):
    """
    Stores an interaction into the vector database.
    We hash or generate an ID based on the count or simply use a random UUID.
    For simplicity, we'll use a count-based ID or unique UUID.
    """
    import uuid
    doc_id = str(uuid.uuid4())
    
    metadata = {
        "intent": intent,
        "entities": json.dumps(entities),
        "response": response
    }
    
    collection.add(
        documents=[user_text],
        metadatas=[metadata],
        ids=[doc_id]
    )

def retrieve_memory(user_text: str, n_results: int = 1) -> str:
    """
    Given a new user text, fetch the top `n_results` past interactions that match semantically.
    Returns a formatted string of past context, or an empty string if none found.
    """
    # If the collection is empty, return empty context
    if collection.count() == 0:
        return ""
    
    # Do a semantic similarity search
    results = collection.query(
        query_texts=[user_text],
        n_results=min(n_results, collection.count())
    )
    
    retrieved_context = []
    
    # Parse the returned query results
    if results and len(results["documents"]) > 0 and len(results["documents"][0]) > 0:
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0] if "distances" in results else None
        
        for i in range(len(docs)):
            dist = distances[i] if distances else 0.0
            # Optional threshold: skip if distance is too high (lower is more similar).
            # e.g., if dist > 1.5, we might ignore it. For now we just include it.
            
            doc = docs[i]
            meta = metas[i]
            intent = meta.get("intent", "")
            response = meta.get("response", "")
            
            context_str = f"PREVIOUS USER INPUT: '{doc}' -> PREVIOUS INTENT: '{intent}' -> PREVIOUS RESPONSE: '{response}'"
            retrieved_context.append(context_str)
            
    return "\n".join(retrieved_context)

if __name__ == "__main__":
    # Test memory script standalone
    print("Testing Vector DB Storage & Retrieval...")
    store_memory("Schedule a meeting with Alice on Friday", "create_meeting", {"person": "Alice"}, "Meeting with Alice scheduled.")
    res = retrieve_memory("Set up a call with Alice tomorrow")
    print("\n[RETRIEVED CONTEXT]")
    print(res)
