"""
=============================================================
MAIN.PY – Healthcare Administration Multi-Agent System
=============================================================
The main entry point that ties all 8 parts together into
a single interactive chatbot.

Run with:
  python main.py

Make sure you've set environment variables:
  export OPENAI_API_KEY="sk-..."
  export OPENWEATHER_API_KEY="..."   (optional – falls back to simulation)
  export NEWS_API_KEY="..."          (optional – falls back to simulation)
=============================================================
"""

import os
import sys
from typing import Optional
from langchain.memory import ConversationBufferMemory

# ── Verify API key before starting ────────────────────────
if not os.environ.get("OPENAI_API_KEY"):
    print("⚠️  OPENAI_API_KEY not set.")
    print("   Run: export OPENAI_API_KEY='sk-your-key-here'")
    sys.exit(1)

print("🏥 City General Hospital – AI Administration Assistant")
print("   Loading components...", end="", flush=True)

# ── Import all parts ───────────────────────────────────────
from part_d_rag import setup_rag_pipeline
from part_e_agents import PlannerAgent, EscalationAgent
from part_g_mcp import MCPAugmentedKnowledgeAgent
from part_h_apis import APIAugmentedSchedulingAgent, WeatherAPIClient, HealthNewsAPIClient
from part_f_langgraph import HealthcareState
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
import operator
from typing import TypedDict, Annotated
from datetime import datetime

print(" ✓")

# ─────────────────────────────────────────────────────────
# Initialize All Components
# ─────────────────────────────────────────────────────────
print("   Setting up RAG pipeline...", end="", flush=True)
rag_chain = setup_rag_pipeline()
print(" ✓")

print("   Connecting MCP servers...", end="", flush=True)
mcp_agent = MCPAugmentedKnowledgeAgent()
print(" ✓")

print("   Initializing agents...", end="", flush=True)
planner = PlannerAgent()
escalation_agent = EscalationAgent()
scheduling_agent = APIAugmentedSchedulingAgent()
print(" ✓")

# Conversation memory (persists across turns in a session)
session_memory = ConversationBufferMemory(
    memory_key="history",
    return_messages=False
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


# ─────────────────────────────────────────────────────────
# Build the Full LangGraph
# ─────────────────────────────────────────────────────────

def planner_node(state):
    plan = planner.analyze(state["user_message"])
    return {
        "intent": plan.get("intent", "general"),
        "confidence": plan.get("confidence", "low"),
        "is_urgent": plan.get("urgent", False),
        "plan_summary": plan.get("summary", ""),
        "processing_log": [f"Planner({plan.get('intent')}, {plan.get('confidence')})"]
    }

def knowledge_node(state):
    # Combine RAG + MCP sources
    answer = mcp_agent.answer(state["user_message"])
    return {
        "response": answer,
        "agent_used": "KnowledgeAgent",
        "processing_log": ["KnowledgeAgent(RAG+MCP)"]
    }

def scheduling_node(state):
    answer = scheduling_agent.run(state["user_message"])
    return {
        "response": answer,
        "agent_used": "SchedulingAgent",
        "processing_log": ["SchedulingAgent(Weather+News APIs)"]
    }

def escalation_node(state):
    answer = escalation_agent.run(state["user_message"])
    return {
        "response": answer,
        "agent_used": "EscalationAgent 🚨",
        "processing_log": ["EscalationAgent(emergency logged)"]
    }

def general_node(state):
    # Use the session memory for general conversation
    history = session_memory.load_memory_variables({}).get("history", "")
    
    prompt = f"""You are a friendly healthcare admin assistant for City General Hospital.
    
Conversation so far:
{history}

Patient says: {state['user_message']}

Respond warmly. If unclear, ask a clarifying question. Keep it concise."""
    
    response = llm.invoke(prompt)
    return {
        "response": response.content,
        "agent_used": "GeneralAgent",
        "processing_log": ["GeneralAgent(memory-aware)"]
    }

def formatter_node(state):
    response = state.get("response", "")
    if "EscalationAgent" not in state.get("agent_used", ""):
        timestamp = datetime.now().strftime("%H:%M")
        footer = f"\n\n─────────────────────────────\n📞 (555) 100-2000  |  🕐 {timestamp}"
        response += footer
    
    # Save to conversation memory
    session_memory.save_context(
        {"input": state["user_message"]},
        {"output": state.get("response", "")}
    )
    
    return {"response": response, "processing_log": ["Formatter: saved to memory"]}

def route(state):
    if state.get("intent") == "emergency" or state.get("is_urgent"):
        return "escalation"
    elif state.get("intent") == "schedule":
        return "scheduling"
    elif state.get("intent") == "knowledge":
        return "knowledge"
    return "general"


# Build graph
print("   Building LangGraph workflow...", end="", flush=True)
graph = StateGraph(HealthcareState)
graph.add_node("planner",    planner_node)
graph.add_node("knowledge",  knowledge_node)
graph.add_node("scheduling", scheduling_node)
graph.add_node("escalation", escalation_node)
graph.add_node("general",    general_node)
graph.add_node("formatter",  formatter_node)
graph.set_entry_point("planner")
graph.add_conditional_edges("planner", route, {
    "emergency":  "escalation",
    "scheduling": "scheduling",
    "knowledge":  "knowledge",
    "general":    "general"
})
graph.add_edge("knowledge",  "formatter")
graph.add_edge("scheduling", "formatter")
graph.add_edge("general",    "formatter")
graph.add_edge("escalation", END)
graph.add_edge("formatter",  END)
app = graph.compile()
print(" ✓\n")


# ─────────────────────────────────────────────────────────
# Interactive Chat Loop
# ─────────────────────────────────────────────────────────

def process_message(user_input: str) -> str:
    """Process one patient message through the full pipeline."""
    result = app.invoke({
        "user_message": user_input,
        "intent": None, "confidence": None,
        "is_urgent": None, "plan_summary": None,
        "response": None, "agent_used": None,
        "processing_log": []
    })
    return result.get("response", "I'm sorry, something went wrong. Please try again."), result


def main():
    print("=" * 60)
    print("  Welcome to City General Hospital's AI Assistant")
    print("  I can help with: appointments, policies, health FAQs")
    print("  Type 'help' for example questions | 'quit' to exit")
    print("=" * 60)
    
    HELP_TEXT = """
Example questions you can ask:
  • "I need to book an appointment with a cardiologist"
  • "What are the ICU visiting hours?"
  • "I have severe chest pain" (triggers emergency response)
  • "What insurance do you accept?"
  • "Can I cancel my appointment?"
  • "Do you offer telehealth?"
  • "What should I bring to my first appointment?"
"""
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ("quit", "exit", "q", "bye"):
                print("\nAssistant: Thank you for contacting City General Hospital. Stay healthy! 👋")
                break
            
            if user_input.lower() == "help":
                print(HELP_TEXT)
                continue
            
            # Process through the full agent pipeline
            response, result = process_message(user_input)
            
            print(f"\nAssistant [{result.get('agent_used', 'System')}]:")
            print(response)
            
            # Debug info (comment out for cleaner output)
            if os.environ.get("DEBUG"):
                print(f"\n[DEBUG] Log: {' → '.join(result.get('processing_log', []))}")
        
        except KeyboardInterrupt:
            print("\n\nAssistant: Goodbye! 👋")
            break
        except Exception as e:
            print(f"\nSystem Error: {e}")
            print("Please try again or call (555) 100-2000 for direct assistance.")


if __name__ == "__main__":
    main()
