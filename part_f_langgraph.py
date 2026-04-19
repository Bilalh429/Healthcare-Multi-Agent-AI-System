"""
=============================================================
PART F: LangGraph Workflow
=============================================================
Converts the multi-agent logic into a formal state machine.

WHY LANGGRAPH?
- Makes control flow explicit and auditable
- Supports branching, loops, and parallel execution
- State is typed – no hidden variables
- Easy to visualize and debug

Graph nodes (one per agent):
  [START] → planner_node → [branch]
                ├─ "emergency"  → escalation_node → [END]
                ├─ "schedule"   → scheduling_node → response_node → [END]
                ├─ "knowledge"  → knowledge_node  → response_node → [END]
                └─ "general"   → response_node   → [END]
=============================================================
"""

from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
import operator
import json

from dotenv import load_dotenv
load_dotenv()

# Import our agents from Part E
from part_e_agents import PlannerAgent, KnowledgeAgent, SchedulingAgent, EscalationAgent

# ─────────────────────────────────────────────────────────
# 1. Define the State Schema
# ─────────────────────────────────────────────────────────
# TypedDict defines the "memory" that flows through the graph.
# Every node reads from and writes to this state.
# Annotated[list, operator.add] means lists are appended, not replaced.
# ─────────────────────────────────────────────────────────

class HealthcareState(TypedDict):
    """The shared state that flows through all nodes in the graph."""
    
    # Patient's original message
    user_message: str
    
    # Planner's classification result
    intent: Optional[str]           # "emergency" | "schedule" | "knowledge" | "general"
    confidence: Optional[str]       # "high" | "medium" | "low"
    is_urgent: Optional[bool]       # True if emergency
    plan_summary: Optional[str]     # one-line description of what patient needs
    
    # Final response to send back to patient
    response: Optional[str]
    
    # Which agent handled this request (for logging/auditing)
    agent_used: Optional[str]
    
    # Log of processing steps (appended by each node)
    processing_log: Annotated[list, operator.add]


# ─────────────────────────────────────────────────────────
# 2. Define Graph Nodes (one function per processing step)
# ─────────────────────────────────────────────────────────

planner = PlannerAgent()
knowledge_agent = KnowledgeAgent()   # no RAG for now; Part G/H will inject it
scheduling_agent = SchedulingAgent()
escalation_agent = EscalationAgent()


def planner_node(state: HealthcareState) -> HealthcareState:
    """
    Node 1: Analyze the patient's message and classify intent.
    Always runs first for every message.
    """
    print("  ▶ planner_node running...")
    
    plan = planner.analyze(state["user_message"])
    
    return {
        "intent": plan.get("intent", "general"),
        "confidence": plan.get("confidence", "low"),
        "is_urgent": plan.get("urgent", False),
        "plan_summary": plan.get("summary", ""),
        "processing_log": [f"Planner: intent={plan.get('intent')} confidence={plan.get('confidence')}"]
    }


def knowledge_node(state: HealthcareState) -> HealthcareState:
    """
    Node 2a: Handle policy/FAQ questions using the knowledge agent.
    Only reached when intent == 'knowledge'.
    """
    print("  ▶ knowledge_node running...")
    
    answer = knowledge_agent.run(
        question=state["user_message"],
        summary=state.get("plan_summary", "")
    )
    
    return {
        "response": answer,
        "agent_used": "KnowledgeAgent",
        "processing_log": ["KnowledgeAgent: retrieved policy/FAQ answer"]
    }


def scheduling_node(state: HealthcareState) -> HealthcareState:
    """
    Node 2b: Handle appointment scheduling requests.
    Only reached when intent == 'schedule'.
    """
    print("  ▶ scheduling_node running...")
    
    answer = scheduling_agent.run(message=state["user_message"])
    
    return {
        "response": answer,
        "agent_used": "SchedulingAgent",
        "processing_log": ["SchedulingAgent: processed appointment request"]
    }


def escalation_node(state: HealthcareState) -> HealthcareState:
    """
    Node 2c: Handle emergencies and urgent cases.
    Only reached when intent == 'emergency' OR is_urgent == True.
    """
    print("  ▶ escalation_node running...")
    
    answer = escalation_agent.run(description=state["user_message"])
    
    return {
        "response": answer,
        "agent_used": "EscalationAgent",
        "processing_log": ["EscalationAgent: 🚨 emergency response generated and escalation logged"]
    }


def general_node(state: HealthcareState) -> HealthcareState:
    """
    Node 2d: Handle greetings and unclear messages.
    """
    print("  ▶ general_node running...")
    
    return {
        "response": (
            "Hello! Welcome to City General Hospital. 😊\n"
            "I can help you with:\n"
            "  • Booking or rescheduling appointments\n"
            "  • Questions about our policies and procedures\n"
            "  • General medical FAQs\n"
            "  • Emergency guidance\n\n"
            "What can I assist you with today?"
        ),
        "agent_used": "GeneralHandler",
        "processing_log": ["GeneralHandler: returned welcome message"]
    }


def response_node(state: HealthcareState) -> HealthcareState:
    """
    Final node: Formats the final response before returning to the user.
    Could add disclaimers, logging, or routing confirmation here.
    """
    print("  ▶ response_node running...")
    
    # Add a footer to non-emergency responses
    if state.get("agent_used") != "EscalationAgent":
        footer = "\n\n---\n📞 Need more help? Call us at (555) 100-2000 | Open Mon–Fri 8AM–6PM"
        current = state.get("response", "")
        return {
            "response": current + footer,
            "processing_log": ["ResponseNode: formatted final response"]
        }
    
    return {"processing_log": ["ResponseNode: emergency response passed through"]}


# ─────────────────────────────────────────────────────────
# 3. Routing Logic (Conditional Edges)
# ─────────────────────────────────────────────────────────

def route_after_planner(state: HealthcareState) -> str:
    """
    Decides which node to visit after the planner.
    This is the branching logic – the "brain" of the graph.
    
    Returns the name of the next node to visit.
    """
    intent = state.get("intent", "general")
    is_urgent = state.get("is_urgent", False)
    
    # Emergency takes priority over intent classification
    if intent == "emergency" or is_urgent:
        return "escalation"
    elif intent == "schedule":
        return "scheduling"
    elif intent == "knowledge":
        return "knowledge"
    else:
        return "general"


# ─────────────────────────────────────────────────────────
# 4. Build the Graph
# ─────────────────────────────────────────────────────────

def build_healthcare_graph() -> StateGraph:
    """Assemble all nodes and edges into a LangGraph workflow."""
    
    # Initialize the graph with our state schema
    graph = StateGraph(HealthcareState)
    
    # Add nodes (name → function)
    graph.add_node("planner", planner_node)
    graph.add_node("knowledge", knowledge_node)
    graph.add_node("scheduling", scheduling_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("general", general_node)
    graph.add_node("response_formatter", response_node)
    
    # Entry point: always start at planner
    graph.set_entry_point("planner")
    
    # Conditional edge from planner: branches based on route_after_planner()
    graph.add_conditional_edges(
        source="planner",
        path=route_after_planner,
        path_map={
            "emergency":  "escalation",
            "scheduling": "scheduling",
            "knowledge":  "knowledge",
            "general":    "general"
        }
    )
    
    # After specialist agents run, all paths go to response_formatter
    graph.add_edge("knowledge", "response_formatter")
    graph.add_edge("scheduling", "response_formatter")
    graph.add_edge("general", "response_formatter")
    
    # Emergency responses bypass the formatter (already formatted by EscalationAgent)
    graph.add_edge("escalation", END)
    
    # After formatting, we're done
    graph.add_edge("response_formatter", END)
    
    # Compile turns the graph definition into an executable runnable
    return graph.compile()


# ─────────────────────────────────────────────────────────
# 5. Run the Graph
# ─────────────────────────────────────────────────────────

def run_healthcare_graph(user_message: str, app=None) -> dict:
    """
    Process a patient message through the LangGraph workflow.
    
    Args:
        user_message: The patient's input text
        app: Compiled LangGraph app (created once, reused across calls)
    
    Returns:
        Final state dict with response, intent, agent_used, and log
    """
    if app is None:
        app = build_healthcare_graph()
    
    # Initial state: only user_message is filled in; everything else is None
    initial_state = {
        "user_message": user_message,
        "intent": None,
        "confidence": None,
        "is_urgent": None,
        "plan_summary": None,
        "response": None,
        "agent_used": None,
        "processing_log": []
    }
    
    print(f"\n{'='*55}")
    print(f"  Processing: \"{user_message[:50]}...\"" if len(user_message) > 50 else f"  Processing: \"{user_message}\"")
    print(f"{'─'*55}")
    
    # .invoke() runs the graph until it hits END
    final_state = app.invoke(initial_state)
    
    print(f"  ✓ Done → Agent: {final_state.get('agent_used')}")
    
    return final_state


# ── Demo ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("🏥 PART F: LangGraph Workflow Demo\n")
    
    # Build the graph once (expensive to build; cheap to run)
    app = build_healthcare_graph()
    
    test_messages = [
        "Hello, I'd like to know about your services",
        "I need to book an appointment for next week",
        "What are your ICU visiting hours?",
        "I'm having trouble breathing and my lips are turning blue",
    ]
    
    for message in test_messages:
        result = run_healthcare_graph(message, app)
        print(f"\nResponse:\n{result['response']}")
        print(f"\nProcessing Log: {' → '.join(result['processing_log'])}")
        print("=" * 55)
