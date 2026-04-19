"""
=============================================================
PART E: Multi-Agent Design
=============================================================
Four specialized agents, each with a focused role:

  1. PlannerAgent    – Understands intent, decides which agent handles the query
  2. KnowledgeAgent  – Retrieves answers from hospital documents via RAG
  3. SchedulingAgent – Handles appointment requests (simulates calendar API)
  4. EscalationAgent – Detects urgent/emergency cases and flags them

Each agent is a class with a .run(input) method.
The PlannerAgent orchestrates the others.
=============================================================
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import json
import re
from datetime import datetime, timedelta
import random

from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

# ─────────────────────────────────────────────────────────
# AGENT 1: PlannerAgent
# ─────────────────────────────────────────────────────────
# Analyzes the patient's message and decides which agent should handle it.
# Returns a structured JSON response with intent classification.
# ─────────────────────────────────────────────────────────

PLANNER_PROMPT = PromptTemplate(
    input_variables=["user_message"],
    template="""You are a medical intake coordinator. Analyze the patient's message and classify it.

Patient message: "{user_message}"

Classify the intent into exactly ONE of these categories:
- "emergency"   : life-threatening symptoms (chest pain, difficulty breathing, stroke signs, unconscious)
- "schedule"    : booking, rescheduling, or cancelling appointments
- "knowledge"   : questions about hospital policies, FAQs, procedures, billing, insurance
- "general"     : greetings, thanks, or unclear messages

Respond ONLY with valid JSON in this exact format (no extra text):
{{
  "intent": "<one of the four categories>",
  "confidence": "<high|medium|low>",
  "summary": "<one sentence describing what the patient needs>",
  "urgent": <true|false>
}}"""
)

planner_chain = PLANNER_PROMPT | llm

class PlannerAgent:
    """Routes patient queries to the appropriate specialist agent."""
    
    def analyze(self, user_message: str) -> dict:
        """
        Analyze a patient message and return a routing decision.
        
        Returns:
            dict with intent, confidence, summary, urgent keys
        """
        response = planner_chain.invoke({"user_message": user_message})
        
        try:
            # Parse the JSON response from the LLM
            result = json.loads(response.content)
        except json.JSONDecodeError:
            # If LLM doesn't return valid JSON, default to knowledge query
            result = {
                "intent": "knowledge",
                "confidence": "low",
                "summary": "Unable to classify. Defaulting to knowledge agent.",
                "urgent": False
            }
        
        return result


# ─────────────────────────────────────────────────────────
# AGENT 2: KnowledgeAgent
# ─────────────────────────────────────────────────────────
# Uses the RAG pipeline (Part D) to retrieve answers from hospital documents.
# ─────────────────────────────────────────────────────────

KNOWLEDGE_PROMPT = PromptTemplate(
    input_variables=["context", "question", "summary"],
    template="""You are a knowledgeable healthcare assistant for City General Hospital.
The intake coordinator has identified this as: {summary}

Use the hospital documents below to answer the patient's question.
Be warm, professional, and concise.

--- Hospital Documents ---
{context}
--------------------------

Patient Question: {question}

Answer:"""
)

class KnowledgeAgent:
    """Answers policy and FAQ questions using RAG."""
    
    def __init__(self, rag_chain=None):
        # rag_chain is injected from Part D setup
        self.rag_chain = rag_chain
        self.fallback_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    
    def run(self, question: str, summary: str = "") -> str:
        """Retrieve answer from hospital documents."""
        
        if self.rag_chain:
            # Use the full RAG pipeline if available
            result = self.rag_chain.invoke({"query": question})
            return result["result"]
        else:
            # Fallback: answer from LLM training knowledge (less accurate)
            fallback_prompt = f"""You are a hospital admin assistant. Answer this question
            about general hospital policies: {question}
            Be helpful but note you're speaking from general knowledge."""
            response = self.fallback_llm.invoke(fallback_prompt)
            return response.content


# ─────────────────────────────────────────────────────────
# AGENT 3: SchedulingAgent
# ─────────────────────────────────────────────────────────
# Handles appointment-related requests.
# Simulates checking a calendar API (Part H connects to a real API).
# ─────────────────────────────────────────────────────────

SCHEDULING_PROMPT = PromptTemplate(
    input_variables=["message", "available_slots", "doctor_list"],
    template="""You are a friendly appointment coordinator for City General Hospital.

Patient's request: {message}

Available appointment slots for the next 3 days:
{available_slots}

Available doctors:
{doctor_list}

Help the patient schedule, reschedule, or cancel their appointment.
Be specific about available dates and times. Confirm the booking details clearly.
If they want to cancel, confirm the cancellation and mention the 4-hour policy."""
)

scheduling_chain = SCHEDULING_PROMPT | llm

class SchedulingAgent:
    """Manages appointment booking, rescheduling, and cancellations."""
    
    # Simulated doctor database
    DOCTORS = {
        "Dr. Sarah Chen": "General Practitioner",
        "Dr. Ahmed Malik": "Cardiologist",
        "Dr. Priya Sharma": "Pediatrician",
        "Dr. James O'Brien": "Orthopedic Surgeon",
        "Dr. Layla Hassan": "Neurologist"
    }
    
    def _generate_available_slots(self) -> str:
        """Simulate fetching available slots from a calendar API."""
        slots = []
        base_date = datetime.now()
        
        for day_offset in range(1, 4):   # next 3 days
            date = base_date + timedelta(days=day_offset)
            date_str = date.strftime("%A, %B %d")
            
            # Randomly generate 2–4 available times per day
            times = random.sample(
                ["9:00 AM", "10:30 AM", "11:00 AM", "2:00 PM", "3:30 PM", "4:00 PM"],
                k=random.randint(2, 4)
            )
            
            for time in sorted(times):
                doctor = random.choice(list(self.DOCTORS.keys()))
                specialty = self.DOCTORS[doctor]
                slots.append(f"  • {date_str} at {time} – {doctor} ({specialty})")
        
        return "\n".join(slots)
    
    def run(self, message: str) -> str:
        """Process a scheduling request."""
        available_slots = self._generate_available_slots()
        
        doctor_list = "\n".join([
            f"  • {name} – {spec}" 
            for name, spec in self.DOCTORS.items()
        ])
        
        response = scheduling_chain.invoke({
            "message": message,
            "available_slots": available_slots,
            "doctor_list": doctor_list
        })
        
        return response.content


# ─────────────────────────────────────────────────────────
# AGENT 4: EscalationAgent
# ─────────────────────────────────────────────────────────
# Detects emergency situations and provides immediate guidance.
# In production, this would also alert on-call staff via Slack/SMS.
# ─────────────────────────────────────────────────────────

ESCALATION_PROMPT = PromptTemplate(
    input_variables=["emergency_description"],
    template="""You are an emergency response assistant at City General Hospital.
A patient has described a POTENTIAL MEDICAL EMERGENCY:

"{emergency_description}"

Your response must:
1. Acknowledge the seriousness immediately
2. Tell them to call 911 if symptoms are severe
3. Give them the ER address: 123 Medical Center Drive, City General Hospital
4. Mention the 24/7 nurse hotline: (555) 100-9999
5. List 2-3 warning signs that mean they must go to ER immediately
6. Stay calm, clear, and reassuring

Be direct and concise – every second matters in an emergency."""
)

escalation_chain = ESCALATION_PROMPT | llm

class EscalationAgent:
    """Handles emergency detection and response."""
    
    # Keywords that trigger emergency classification
    EMERGENCY_KEYWORDS = [
        "chest pain", "heart attack", "can't breathe", "difficulty breathing",
        "stroke", "unconscious", "not breathing", "bleeding heavily",
        "seizure", "overdose", "collapsed", "unresponsive", "severe pain"
    ]
    
    def is_emergency(self, message: str) -> bool:
        """Quick keyword check before LLM classification."""
        message_lower = message.lower()
        return any(kw in message_lower for kw in self.EMERGENCY_KEYWORDS)
    
    def run(self, description: str) -> str:
        """Generate emergency response and log the escalation."""
        
        # Log the escalation (in production: send to Slack, PagerDuty, etc.)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n🚨 [ESCALATION LOG {timestamp}] Emergency query detected: {description[:80]}...")
        
        response = escalation_chain.invoke({"emergency_description": description})
        return f"🚨 URGENT: {response.content}"


# ─────────────────────────────────────────────────────────
# ORCHESTRATOR: Multi-Agent Coordinator
# ─────────────────────────────────────────────────────────

class HealthcareMultiAgent:
    """
    Coordinates all agents:
      PlannerAgent → routes → KnowledgeAgent | SchedulingAgent | EscalationAgent
    """
    
    def __init__(self, rag_chain=None):
        self.planner = PlannerAgent()
        self.knowledge = KnowledgeAgent(rag_chain=rag_chain)
        self.scheduling = SchedulingAgent()
        self.escalation = EscalationAgent()
    
    def handle(self, user_message: str) -> dict:
        """
        Process a patient message through the full multi-agent pipeline.
        
        Returns:
            dict with intent, agent_used, and response
        """
        # Step 1: Planner classifies the intent
        plan = self.planner.analyze(user_message)
        intent = plan["intent"]
        
        print(f"\n🧭 Planner → Intent: {intent} | Confidence: {plan['confidence']}")
        print(f"   Summary: {plan['summary']}")
        
        # Step 2: Route to the appropriate agent
        if intent == "emergency" or plan.get("urgent"):
            response = self.escalation.run(user_message)
            agent_used = "EscalationAgent"
        
        elif intent == "schedule":
            response = self.scheduling.run(user_message)
            agent_used = "SchedulingAgent"
        
        elif intent == "knowledge":
            response = self.knowledge.run(user_message, plan["summary"])
            agent_used = "KnowledgeAgent"
        
        else:  # general
            response = "Hello! Welcome to City General Hospital. How can I assist you today? You can ask about appointments, our policies, or any healthcare-related questions."
            agent_used = "DefaultHandler"
        
        return {
            "intent": intent,
            "agent_used": agent_used,
            "plan": plan,
            "response": response
        }


# ── Demo ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("🏥 PART E: Multi-Agent System Demo")
    print("(Running without RAG – using fallback LLM for knowledge queries)\n")
    
    system = HealthcareMultiAgent(rag_chain=None)
    
    test_cases = [
        "Hi there!",                                        # general
        "I need to book an appointment with a cardiologist", # schedule
        "What insurance plans do you accept?",               # knowledge
        "I have severe chest pain and my left arm is numb",  # emergency
        "Can I cancel my appointment that's in 2 hours?",   # schedule
        "What are the visiting hours for ICU?",              # knowledge
    ]
    
    for message in test_cases:
        print(f"\n{'─'*55}")
        print(f"Patient: {message}")
        result = system.handle(message)
        print(f"Agent:   [{result['agent_used']}]")
        print(f"Response: {result['response'][:200]}...")
