"""
=============================================================
PART C: Conversation Memory
=============================================================
Demonstrates two memory strategies:
  1. ConversationBufferMemory  – stores every message verbatim
  2. ConversationSummaryMemory – summarizes old messages to save tokens

Why does memory matter?
Without memory, every message is treated as a fresh conversation.
The patient would have to repeat themselves every turn.
With memory, the bot remembers context ("you mentioned earlier you have diabetes...").
=============================================================
"""

from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain.chains import ConversationChain
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv
load_dotenv()

# ── Shared LLM ────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# ── Healthcare-specific system prompt ─────────────────────
SYSTEM_PROMPT = """You are a healthcare administration assistant for City General Hospital.
You help with appointments, policies, billing, and general FAQs.
You remember everything the patient has told you in this conversation.
Always address the patient respectfully.

Current conversation:
{history}
Human: {input}
Assistant:"""

healthcare_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=SYSTEM_PROMPT
)

# ─────────────────────────────────────────────────────────
# STRATEGY 1: ConversationBufferMemory
# ─────────────────────────────────────────────────────────
# Keeps a verbatim copy of every message in memory.
# PRO:  Perfect recall – nothing is lost.
# CON:  Token usage grows with every turn; expensive for long chats.
# BEST FOR: Short conversations (patient calls with 5–10 turns).
# ─────────────────────────────────────────────────────────

buffer_memory = ConversationBufferMemory(
    memory_key="history",       # must match {history} in your prompt
    return_messages=False        # False = plain text; True = list of message objects
)

buffer_chain = ConversationChain(
    llm=llm,
    memory=buffer_memory,
    prompt=healthcare_prompt,
    verbose=False               # set True to see the full prompt being sent to the LLM
)

# ─────────────────────────────────────────────────────────
# STRATEGY 2: ConversationSummaryMemory
# ─────────────────────────────────────────────────────────
# Summarizes the conversation history after each turn.
# PRO:  Token-efficient – stays compact even in long conversations.
# CON:  Minor loss of detail in the summary.
# BEST FOR: Long multi-session conversations (e.g. ongoing patient cases).
# ─────────────────────────────────────────────────────────

summary_memory = ConversationSummaryMemory(
    llm=llm,                    # uses the LLM to generate summaries
    memory_key="history",
    return_messages=False
)

summary_chain = ConversationChain(
    llm=llm,
    memory=summary_memory,
    prompt=healthcare_prompt,
    verbose=False
)


# ── Helper: run a multi-turn conversation ─────────────────
def run_conversation(chain, turns: list[tuple[str, str]], chain_name: str):
    """
    Simulate a multi-turn patient conversation.
    
    Args:
        chain: the ConversationChain to use
        turns: list of (patient_message, description) tuples
        chain_name: label for display
    """
    print(f"\n{'='*60}")
    print(f"  Memory Strategy: {chain_name}")
    print(f"{'='*60}")
    
    for patient_msg, description in turns:
        print(f"\n[Turn: {description}]")
        print(f"Patient: {patient_msg}")
        response = chain.predict(input=patient_msg)
        print(f"Assistant: {response}")
    
    # Show what's stored in memory
    print(f"\n--- Memory Contents ({chain_name}) ---")
    print(chain.memory.load_memory_variables({})["history"] or "(empty)")


# ── Demo conversation script ───────────────────────────────
PATIENT_CONVERSATION = [
    ("Hi, my name is Sara Ahmed. I have a question about my appointment.",
     "Introduction"),
    
    ("I booked an appointment for tomorrow at 2 PM with Dr. Smith but I need to reschedule.",
     "States the problem"),
    
    ("I have diabetes and high blood pressure. Will I need to bring my medication list?",
     "Provides medical context"),
    
    ("What is the cancellation fee if I cancel now?",
     "Policy question – bot should remember she has an appointment tomorrow"),
    
    ("Thanks. Also, do you accept Aetna insurance?",
     "New question – bot should still know it's Sara"),
]


if __name__ == "__main__":
    print("\n🏥 PART C: Memory Strategies Demo")
    print("We run the SAME conversation through two different memory types.")
    
    # Run with Buffer Memory
    run_conversation(buffer_chain, PATIENT_CONVERSATION, "ConversationBufferMemory")
    
    # Reset for a clean run with Summary Memory
    run_conversation(summary_chain, PATIENT_CONVERSATION, "ConversationSummaryMemory")
    
    print("\n\n📊 COMPARISON SUMMARY:")
    print("""
    Buffer Memory:
      - Stores every message word-for-word
      - Grows linearly with conversation length
      - Perfect for short sessions
      
    Summary Memory:
      - Compresses history into a running summary
      - Token-efficient for long conversations
      - Small risk of losing minor details
      
    For our healthcare system, we use BOTH:
      - Buffer memory within a single session (current turn)
      - Summary memory for returning patients (across sessions)
    """)


def get_buffer_chain():
    """Return a fresh buffer memory chain (used by later parts)."""
    mem = ConversationBufferMemory(memory_key="history", return_messages=False)
    return ConversationChain(
        llm=llm,
        memory=mem,
        prompt=healthcare_prompt,
        verbose=False
    )
