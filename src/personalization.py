"""
personalization.py
==================
Handles user-specific history and profile building based on behavior frequency.
"""

import os
import json
from collections import Counter

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "user_history.json")

def _load_history() -> dict:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def _save_history(data: dict):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def store_user_interaction(user_id: str, message: str, intent: str, entities: dict, response: str):
    data = _load_history()
    
    if user_id not in data:
        data[user_id] = []
        
    data[user_id].append({
        "message": message,
        "intent": intent,
        "entities": entities,
        "response": response
    })
    
    _save_history(data)

def get_user_history(user_id: str) -> list:
    data = _load_history()
    return data.get(user_id, [])

def build_user_profile(user_id: str) -> dict:
    history = get_user_history(user_id)
    
    if not history:
        return {}
        
    intents = []
    all_entities = {}
    
    for interaction in history:
        intent = interaction.get("intent")
        if intent and intent != "unknown":
            intents.append(intent)
            
        entities = interaction.get("entities", {})
        for k, v in entities.items():
            if k not in all_entities:
                all_entities[k] = []
            if isinstance(v, str):
                all_entities[k].append(v)
            elif isinstance(v, list):
                all_entities[k].extend(v)
                
    # Analyze most frequent intent
    most_common_intent = Counter(intents).most_common(1)[0][0] if intents else None
    
    # Analyze most frequent entities
    common_entities = {}
    for k, values in all_entities.items():
        if values:
            common_entities[k] = Counter(values).most_common(1)[0][0]
            
    # Compile simple profile
    profile = {}
    if most_common_intent:
        profile["frequent_intent"] = most_common_intent
    
    # Group entities under something like "common_attributes" to make it nice
    if common_entities:
        profile["common_attributes"] = common_entities
    
    return profile
