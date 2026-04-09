import streamlit as st
from src.pipeline import nlp_pipeline

st.set_page_config(page_title="Semantic Memory AI", layout="wide")

st.markdown("""
<style>
    html, body, [class*="css"] {
        font-family: "Gill Sans", "Gill Sans MT", Calibri, "Trebuchet MS", sans-serif !important;
    }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
    }
    div[data-testid="stChatMessage"] {
        border-radius: 15px !important;
        padding: 15px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.03) !important;
        margin-bottom: 15px !important;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #f0f7ff !important;
        border: 1px solid #e1efff !important;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        background-color: #ffffff !important;
        border: 1px solid #f0f0f0 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("Semantic Memory AI Assistant")
st.markdown("Interact below to test how the AI tracks your Intent, extracts your Entities, remembers context, and **learns your behavior**.")

# User identification
st.sidebar.title("Personalization Engine")
user_id = st.sidebar.text_input("Enter User ID", "user_1")

if "current_user" not in st.session_state:
    st.session_state.current_user = user_id

if st.session_state.current_user != user_id:
    st.session_state.current_user = user_id
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        if msg["role"] == "assistant":
            with st.expander("Pipeline Data"):
                st.code(f"Intent: {msg['intent']}\nEntities: {msg['entities']}\nMemory Used: {msg['memory_used']}", language="json")
                if msg.get("user_profile"):
                    st.write("**User Profile Insights:**")
                    st.json(msg["user_profile"])

user_input = st.chat_input("Enter a query...")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)
    
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            try:
                result = nlp_pipeline(user_input, user_id=user_id)
                
                ai_response = result["response"]
                intent = result["intent"]
                entities = result["entities"]
                memory_used = result["memory_used"]
                user_profile = result.get("user_profile", {})
                
                st.write(ai_response)
                
                if memory_used:
                    st.caption("Historical Context Engaged")
                if user_profile:
                    st.caption("Personalized Context Engaged")
                
                with st.expander("Pipeline Data"):
                    st.code(f"Intent: {intent}\nEntities: {entities}\nMemory Used: {memory_used}", language="json")
                    if user_profile:
                        st.write("**User Profile Insights:**")
                        st.json(user_profile)
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": ai_response,
                    "intent": intent,
                    "entities": entities,
                    "memory_used": memory_used,
                    "user_profile": user_profile
                })
            
            except Exception as e:
                st.error(f"Error: {str(e)}")
