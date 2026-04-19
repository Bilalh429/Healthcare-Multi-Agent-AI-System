"""
=============================================================
PART B: Basic LangChain Chatbot
=============================================================
A simple healthcare chatbot using ChatOpenAI + PromptTemplate.
This is the foundation we build all other parts on top of.
=============================================================
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import os

from dotenv import load_dotenv
load_dotenv()
# ── Setup ──────────────────────────────────────────────────
# Set your API key in your terminal: export OPENAI_API_KEY="sk-..."
# Or add to a .env file and use python-dotenv
os.environ.get("OPENAI_API_KEY", "your-api-key-here")

# ── 1. Initialize the language model ──────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",       # cost-effective model, swap to gpt-4o for better quality
    temperature=0.3,            # lower = more factual/consistent answers
    max_tokens=512
)

# ── 2. Create a PromptTemplate ─────────────────────────────
# PromptTemplate lets you define reusable prompts with variables (slots)
healthcare_prompt = PromptTemplate(
    input_variables=["user_question"],
    template="""You are a professional healthcare administration assistant for City General Hospital.
Your role is to help patients and staff with:
- Appointment scheduling and cancellations
- Hospital policies and procedures
- General medical FAQs (non-diagnostic)
- Directing emergencies to appropriate services

Always be empathetic, clear, and professional. If a question requires a doctor's diagnosis,
remind the user you cannot provide medical advice and suggest they speak to a physician.

Patient Question: {user_question}

Your Response:"""
)

# ── 3. Create the chain (modern LCEL style: prompt | llm) ──
# LangChain Expression Language (LCEL) uses the pipe operator to chain components
healthcare_chain = healthcare_prompt | llm

# ── 4. Run the chatbot ─────────────────────────────────────
def basic_chat(user_input: str) -> str:
    """Send a message and get a response from the basic chatbot."""
    response = healthcare_chain.invoke({"user_question": user_input})
    # ChatOpenAI returns an AIMessage object; .content extracts the text
    return response.content

# ── 5. Interactive loop for testing ───────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  City General Hospital – Admin Assistant (Basic Mode)")
    print("  Type 'quit' to exit")
    print("=" * 60)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        response = basic_chat(user_input)
        print(f"\nAssistant: {response}")

# ── Quick test (runs when imported in other parts) ─────────
def run_part_b_demo():
    test_questions = [
        "What are the visiting hours for the ICU?",
        "How do I cancel my appointment?",
        "I have chest pains. What should I do?"
    ]
    print("\n--- PART B DEMO: Basic Chatbot ---")
    for q in test_questions:
        print(f"\nQ: {q}")
        print(f"A: {basic_chat(q)}")
