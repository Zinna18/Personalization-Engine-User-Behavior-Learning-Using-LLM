"""
llm_module.py
=============
Universal LLM-based NLP module using Groq.
Output: intent + entities + response only.
"""

import os
import json
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_MESSAGE = """
You are an expert universal intent classifier and entity extractor.
You handle ANY domain: scheduling, e-commerce, banking, healthcare, travel, HR, IoT, support, social, education, food, gaming, finance, and more.
Always respond with ONLY valid JSON — no markdown, no explanation, nothing else.

EXAMPLES:

Input: "Schedule a meeting with Alice on Friday at 10am in the boardroom"
Output: {"intent":"create_meeting","entities":{"person":"Alice","date":"Friday","time":"10am","location":"boardroom"},"response":"Your meeting with Alice has been scheduled for Friday at 10 AM in the boardroom."}

Input: "Order 2 large pepperoni pizzas to my home"
Output: {"intent":"place_order","entities":{"items":"2 large pepperoni pizzas","delivery_location":"home"},"response":"Your order of 2 large pepperoni pizzas has been placed for delivery to your home."}

Input: "Transfer $200 to Ravi's account"
Output: {"intent":"transfer_money","entities":{"amount":"$200","recipient":"Ravi"},"response":"A transfer of $200 to Ravi's account has been initiated successfully."}

Input: "Book a flight from Chennai to Singapore on 20th August"
Output: {"intent":"book_flight","entities":{"origin":"Chennai","destination":"Singapore","date":"20th August"},"response":"Your flight from Chennai to Singapore on 20th August has been booked."}

Input: "Turn off the bedroom lights"
Output: {"intent":"control_device","entities":{"device":"bedroom lights","action":"turn off"},"response":"The bedroom lights have been turned off."}

Input: "Remind me to take my insulin at 7am"
Output: {"intent":"set_reminder","entities":{"task":"take insulin","time":"7am"},"response":"I'll remind you to take your insulin at 7 AM."}

Input: "Show me today's stock price of Reliance"
Output: {"intent":"query_stock_price","entities":{"company":"Reliance","date":"today"},"response":"Fetching today's stock price of Reliance for you."}

Input: "What is the weather in Mumbai tomorrow?"
Output: {"intent":"query_weather","entities":{"location":"Mumbai","date":"tomorrow"},"response":"Fetching the weather forecast for Mumbai tomorrow."}

Input: "Cancel my Netflix subscription"
Output: {"intent":"cancel_subscription","entities":{"service":"Netflix"},"response":"Your Netflix subscription has been successfully cancelled."}

Input: "Send a message to Priya saying I'll be late"
Output: {"intent":"send_message","entities":{"recipient":"Priya","message_content":"I'll be late"},"response":"Your message to Priya has been sent."}

Input: "Apply for 2 days sick leave from tomorrow"
Output: {"intent":"apply_leave","entities":{"type":"sick leave","duration":"2 days","start_date":"tomorrow"},"response":"Your 2-day sick leave starting tomorrow has been submitted."}

Input: "Play Shape of You by Ed Sheeran"
Output: {"intent":"play_media","entities":{"song":"Shape of You","artist":"Ed Sheeran"},"response":"Now playing Shape of You by Ed Sheeran."}

Input: "Track my order #98765"
Output: {"intent":"track_order","entities":{"order_id":"#98765"},"response":"Fetching the latest status for your order #98765."}

Input: "Set the thermostat to 24 degrees"
Output: {"intent":"set_temperature","entities":{"device":"thermostat","temperature":"24","unit":"Celsius"},"response":"The thermostat has been set to 24°C."}

Input: "Enroll me in the Machine Learning course"
Output: {"intent":"enroll_course","entities":{"course":"Machine Learning"},"response":"You have been successfully enrolled in the Machine Learning course."}

Input: "What is my account balance?"
Output: {"intent":"query_balance","entities":{},"response":"Fetching your current account balance."}

Input: "My internet is not working since morning"
Output: {"intent":"report_issue","entities":{"issue":"internet not working","time_reference":"since morning"},"response":"We've logged your internet connectivity issue and our team will look into it shortly."}
""".strip()

MASTER_PROMPT = """
Analyze this user input and return ONLY a JSON object with exactly 3 fields:

{{
  "intent":   "<snake_case label describing what the user wants>",
  "entities": {{ <all relevant key-value pairs extracted from the text, only what is present> }},
  "response": "<one clear, friendly sentence confirming or answering the request, referencing all entities>"
}}

Rules:
- intent must be a clear snake_case verb phrase (e.g. book_flight, query_stock_price, query_booking)
- entities: extract every useful piece of information present in the text.
- response: ONE sentence. **CRITICAL**: If the "PREVIOUS CONTEXT" provides the specific answer to the user's question (e.g., they ask "when did you book it?" and the context says "tomorrow"), your response MUST directly answer their question using that context information! For new queries where the answer isn't in memory, respond normally (confirming actions or saying "fetching data").
- If a USER PROFILE is provided, use its insights (like preferred times, common contacts, standard locations) to implicitly fill missing information and personalize the "response" field if relevant.
- Never ask follow-up questions.
- Output ONLY the JSON. Nothing else.

{user_profile}
{retrieved_context}

USER INPUT: {user_input}
""".strip()


def _clean_entities(entities: dict) -> dict:
    return {k: v for k, v in entities.items() if v is not None and v != "null" and v != ""}


def generate_response(user_text: str, retrieved_context: str = "", user_profile: dict = None, **kwargs) -> dict:
    """
    Detect intent, extract entities, generate response for any user input.

    Returns: { "intent": str, "entities": dict, "response": str }
    """
    if retrieved_context.strip():
        context_block = f"PREVIOUS CONTEXT (Use this to understand cross-references if the user is vaguely referring to past items):\n{retrieved_context}\n"
    else:
        context_block = ""
        
    profile_block = ""
    if user_profile:
        profile_block = f"USER PROFILE (Past behavior insights to personalize response):\n{json.dumps(user_profile)}\n"
        
    prompt = MASTER_PROMPT.format(user_input=user_text, retrieved_context=context_block, user_profile=profile_block)

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        max_tokens=300,
        temperature=0.0,
        top_p=1.0,
        messages=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user",   "content": prompt}
        ]
    )

    raw = completion.choices[0].message.content.strip()

    try:
        clean = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        return {
            "intent":   "unknown",
            "entities": {},
            "response": raw
        }

    return {
        "intent":   parsed.get("intent", "unknown"),
        "entities": _clean_entities(parsed.get("entities", {})),
        "response": parsed.get("response", "")
    }


if __name__ == "__main__":
    tests = [
        "Schedule a meeting with John tomorrow at 3pm",
        "Transfer $200 to Ravi's account",
        "Show me today's stock price of Reliance",
        "Book a flight from Chennai to Dubai on 15th July",
        "Turn off the bedroom lights",
        "What is the weather in Delhi this weekend?",
        "Cancel my Netflix subscription",
        "Remind me to take medicine at 8pm",
        "Play Blinding Lights by The Weeknd",
        "Track my order #12345",
    ]

    print("=" * 65)
    for i, text in enumerate(tests, 1):
        r = generate_response(text)
        print(f"[{i:02d}] {text}")
        print(f"     intent  : {r['intent']}")
        print(f"     entities: {r['entities']}")
        print(f"     response: {r['response']}")
        print("-" * 65)
