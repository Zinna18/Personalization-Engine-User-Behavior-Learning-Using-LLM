"""
pipeline.py — NLP pipeline wrapper.
Output: intent + entities + response only.
"""

from src.llm_module import generate_response
from src.memory import store_memory, retrieve_memory
from src.personalization import build_user_profile, store_user_interaction

def nlp_pipeline(text: str, user_id: str = "default_user", **kwargs) -> dict:
    # 1. Retrieve similar past context
    retrieved_data = retrieve_memory(user_text=text)
    
    # 2. Extract user behavior profile
    user_profile = build_user_profile(user_id)
    
    # 3. Generate response with LLM, passing the context and profile
    result = generate_response(
        user_text=text, 
        retrieved_context=retrieved_data,
        user_profile=user_profile
    )
    
    # 4. Store the current interaction in semantic memory
    store_memory(
        user_text=text,
        intent=result["intent"],
        entities=result["entities"],
        response=result["response"]
    )
    
    # 5. Store current interaction in user history for personalization
    store_user_interaction(
        user_id=user_id,
        message=text,
        intent=result["intent"],
        entities=result["entities"],
        response=result["response"]
    )
    
    return {
        "original_text": text,
        "intent":        result["intent"],
        "entities":      result["entities"],
        "response":      result["response"],
        "memory_used":   bool(retrieved_data.strip()),
        "user_profile":  user_profile
    }
