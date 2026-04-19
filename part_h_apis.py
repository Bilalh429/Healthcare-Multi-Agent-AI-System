"""
=============================================================
PART H: External API Integration
=============================================================
Integrates two external APIs into the agent workflow:

  API 1: OpenWeatherMap API
    - Checks current weather for patient travel advisories
    - "Should I drive in for my appointment tomorrow?"
    - Endpoint: api.openweathermap.org/data/2.5/weather

  API 2: NewsAPI
    - Surfaces active health alerts and disease outbreak news
    - "Are there any health warnings I should know about?"  
    - Endpoint: newsapi.org/v2/everything

These APIs are called by the SchedulingAgent when relevant
and by a new HealthAlertsAgent that joins the graph.

Setup:
  export OPENWEATHER_API_KEY="your-key"   (free at openweathermap.org)
  export NEWS_API_KEY="your-key"          (free at newsapi.org)
=============================================================
"""

import os
import requests
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# Hospital's city (used for weather lookups)
HOSPITAL_CITY = "New York"
HOSPITAL_COUNTRY = "US"

# ─────────────────────────────────────────────────────────
# API 1: OpenWeatherMap
# ─────────────────────────────────────────────────────────

class WeatherAPIClient:
    """Fetches current weather data for patient travel advisories."""
    
    BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("OPENWEATHER_API_KEY", "DEMO_KEY")
    
    def get_current_weather(self, city: str = HOSPITAL_CITY) -> dict:
        """
        Fetch current weather.
        Returns a clean dict with the most useful fields.
        Falls back to simulated data if the API key is not set.
        """
        if self.api_key in ("DEMO_KEY", "your-key", None):
            # Simulated response for development/testing
            print("  [WeatherAPI] Using simulated data (set OPENWEATHER_API_KEY for real data)")
            return self._simulated_weather()
        
        params = {
            "q": f"{city},{HOSPITAL_COUNTRY}",
            "appid": self.api_key,
            "units": "metric"   # Celsius; use "imperial" for Fahrenheit
        }
        
        try:
            response = requests.get(self.BASE_URL, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            return {
                "city": data["name"],
                "temperature_c": round(data["main"]["temp"], 1),
                "feels_like_c": round(data["main"]["feels_like"], 1),
                "description": data["weather"][0]["description"],
                "humidity_pct": data["main"]["humidity"],
                "wind_speed_ms": round(data["wind"]["speed"], 1),
                "visibility_m": data.get("visibility", 10000),
                "condition_code": data["weather"][0]["id"],
                "timestamp": datetime.now().isoformat()
            }
        
        except requests.RequestException as e:
            print(f"  [WeatherAPI] Error: {e}")
            return self._simulated_weather()
    
    def _simulated_weather(self) -> dict:
        """Return simulated good-weather data for demo purposes."""
        return {
            "city": HOSPITAL_CITY,
            "temperature_c": 18.5,
            "feels_like_c": 17.2,
            "description": "partly cloudy",
            "humidity_pct": 65,
            "wind_speed_ms": 3.2,
            "visibility_m": 10000,
            "condition_code": 802,
            "timestamp": datetime.now().isoformat()
        }
    
    def get_travel_advisory(self, weather: dict) -> str:
        """
        Translate raw weather data into a human-readable travel advisory.
        Uses weather condition codes from OpenWeatherMap's standard codes.
        """
        code = weather.get("condition_code", 800)
        temp = weather.get("temperature_c", 20)
        visibility = weather.get("visibility_m", 10000)
        
        # Classify conditions
        if code < 300:        # Thunderstorm
            severity = "severe"
            advisory = "Thunderstorms are active. Consider rescheduling or arranging transport."
        elif code < 400:      # Drizzle
            severity = "mild"
            advisory = "Light drizzle expected. Bring an umbrella; drive cautiously."
        elif code < 600:      # Rain
            severity = "moderate"
            advisory = "Rain is forecast. Allow extra travel time; roads may be slippery."
        elif code < 700:      # Snow
            severity = "severe" if code >= 620 else "moderate"
            advisory = "Snow expected. Patients with mobility issues should arrange transport."
        elif code < 800:      # Fog/haze
            severity = "moderate" if visibility < 1000 else "mild"
            advisory = "Low visibility conditions. Drive slowly and use headlights."
        else:                 # Clear/cloudy (800-804)
            severity = "none"
            advisory = "Good travel conditions for your appointment."
        
        return {
            "severity": severity,
            "advisory": advisory,
            "summary": (
                f"{weather['description'].title()} | "
                f"{temp}°C | "
                f"Wind: {weather['wind_speed_ms']} m/s"
            )
        }


# ─────────────────────────────────────────────────────────
# API 2: NewsAPI – Health Alerts
# ─────────────────────────────────────────────────────────

class HealthNewsAPIClient:
    """Fetches current health alerts and medical news."""
    
    BASE_URL = "https://newsapi.org/v2/everything"
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("NEWS_API_KEY", "DEMO_KEY")
    
    def get_health_alerts(self, city: str = HOSPITAL_CITY) -> list[dict]:
        """
        Search for recent health news relevant to the hospital's area.
        Returns a list of article summaries.
        """
        if self.api_key in ("DEMO_KEY", "your-key", None):
            print("  [NewsAPI] Using simulated data (set NEWS_API_KEY for real data)")
            return self._simulated_health_news()
        
        params = {
            "q": f"health alert disease outbreak {city}",
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 3,              # top 3 articles only
            "apiKey": self.api_key
        }
        
        try:
            response = requests.get(self.BASE_URL, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            articles = []
            for article in data.get("articles", [])[:3]:
                articles.append({
                    "title": article.get("title", ""),
                    "source": article.get("source", {}).get("name", "Unknown"),
                    "published": article.get("publishedAt", "")[:10],
                    "description": article.get("description", "")[:200],
                    "url": article.get("url", "")
                })
            
            return articles
        
        except requests.RequestException as e:
            print(f"  [NewsAPI] Error: {e}")
            return self._simulated_health_news()
    
    def _simulated_health_news(self) -> list[dict]:
        """Simulated health news for development."""
        return [
            {
                "title": "CDC Issues Seasonal Flu Advisory for Northeast Region",
                "source": "CDC",
                "published": "2024-12-01",
                "description": "The CDC recommends flu vaccinations as flu season peaks. High-risk groups including elderly and immunocompromised patients should take extra precautions.",
                "url": "https://cdc.gov"
            },
            {
                "title": "Local Health Department: RSV Cases Rising in City Schools",
                "source": "City Health Dept",
                "published": "2024-11-28",
                "description": "RSV cases have increased 40% in the past two weeks. Parents of young children and elderly residents should monitor for symptoms.",
                "url": "https://health.cityname.gov"
            }
        ]
    
    def summarize_alerts(self, articles: list[dict]) -> str:
        """Produce a concise summary of health news for patient briefing."""
        if not articles:
            return "No current health alerts for your area."
        
        headlines = "\n".join([
            f"  • [{a['source']}] {a['title']} ({a['published']})"
            for a in articles
        ])
        
        return f"Current Health Alerts:\n{headlines}"


# ─────────────────────────────────────────────────────────
# API-Augmented Scheduling Agent
# ─────────────────────────────────────────────────────────

SCHEDULING_WITH_APIS_PROMPT = PromptTemplate(
    input_variables=["message", "available_slots", "weather_info", "health_alerts"],
    template="""You are a friendly appointment coordinator for City General Hospital.

Patient's request: {message}

Available appointment slots:
{available_slots}

Current weather and travel advisory:
{weather_info}

Active health alerts in the area:
{health_alerts}

Help the patient:
1. Book/reschedule/cancel as requested
2. Mention the weather advisory if it might affect their travel
3. Note any relevant health alerts (e.g., flu season advice to get vaccinated)
4. Be warm, professional, and concise."""
)

scheduling_with_apis_chain = SCHEDULING_WITH_APIS_PROMPT | llm

class APIAugmentedSchedulingAgent:
    """
    Enhanced SchedulingAgent that incorporates:
    - Live weather data for travel advisories
    - Health news alerts for patient awareness
    """
    
    SAMPLE_SLOTS = """
  • Monday, Dec 9 at 9:00 AM – Dr. Sarah Chen (GP)
  • Monday, Dec 9 at 2:30 PM – Dr. Ahmed Malik (Cardiology)
  • Tuesday, Dec 10 at 10:00 AM – Dr. Priya Sharma (Pediatrics)
  • Tuesday, Dec 10 at 3:00 PM – Dr. James O'Brien (Orthopedics)
  • Wednesday, Dec 11 at 11:00 AM – Dr. Sarah Chen (GP)"""
    
    def __init__(self):
        self.weather_client = WeatherAPIClient()
        self.news_client = HealthNewsAPIClient()
    
    def run(self, message: str) -> str:
        """Process scheduling request with weather and health context."""
        
        print("\n  [API Calls] Fetching live data...")
        
        # Call Weather API
        weather_data = self.weather_client.get_current_weather()
        travel = self.weather_client.get_travel_advisory(weather_data)
        weather_info = f"{weather_data['description'].title()}, {weather_data['temperature_c']}°C. {travel['advisory']}"
        
        # Call News API
        articles = self.news_client.get_health_alerts()
        health_alerts = self.news_client.summarize_alerts(articles)
        
        response = scheduling_with_apis_chain.invoke({
            "message": message,
            "available_slots": self.SAMPLE_SLOTS,
            "weather_info": weather_info,
            "health_alerts": health_alerts
        })
        
        return response.content


# ─────────────────────────────────────────────────────────
# Main Entry Point: Full System with All Parts Integrated
# ─────────────────────────────────────────────────────────

def run_full_system_demo():
    """
    Demonstrates the complete integrated system:
    LangGraph + Memory + RAG + Multi-Agents + MCP + External APIs
    """
    from part_d_rag import setup_rag_pipeline
    from part_g_mcp import MCPAugmentedKnowledgeAgent
    from part_f_langgraph import build_healthcare_graph, HealthcareState
    from langgraph.graph import StateGraph, END
    from part_e_agents import PlannerAgent, EscalationAgent
    from typing import TypedDict, Annotated, Optional
    import operator
    
    print("🏥 PART H: Full Integrated System Demo")
    print("Loading all components...\n")
    
    # Initialize all components
    rag_chain = setup_rag_pipeline()
    mcp_agent = MCPAugmentedKnowledgeAgent()
    scheduling_agent = APIAugmentedSchedulingAgent()
    planner = PlannerAgent()
    escalation_agent = EscalationAgent()
    
    def full_knowledge_node(state: HealthcareState) -> HealthcareState:
        answer = mcp_agent.answer(state["user_message"])
        return {"response": answer, "agent_used": "MCPKnowledgeAgent", "processing_log": ["MCPKnowledge: answered from local+drive docs"]}
    
    def full_scheduling_node(state: HealthcareState) -> HealthcareState:
        answer = scheduling_agent.run(state["user_message"])
        return {"response": answer, "agent_used": "APISchedulingAgent", "processing_log": ["APIScheduling: included weather+health alerts"]}
    
    def full_escalation_node(state: HealthcareState) -> HealthcareState:
        answer = escalation_agent.run(state["user_message"])
        return {"response": answer, "agent_used": "EscalationAgent", "processing_log": ["Escalation: emergency response sent"]}
    
    def full_planner_node(state: HealthcareState) -> HealthcareState:
        plan = planner.analyze(state["user_message"])
        return {
            "intent": plan.get("intent", "general"),
            "confidence": plan.get("confidence", "low"),
            "is_urgent": plan.get("urgent", False),
            "plan_summary": plan.get("summary", ""),
            "processing_log": [f"Planner: {plan.get('intent')}"]
        }
    
    def route(state):
        if state.get("intent") == "emergency" or state.get("is_urgent"):
            return "escalation"
        elif state.get("intent") == "schedule":
            return "scheduling"
        elif state.get("intent") == "knowledge":
            return "knowledge"
        return "general"
    
    def general_node(state):
        return {"response": "Hello! How can I help you today with appointments, policies, or health questions?", "agent_used": "General", "processing_log": ["General: welcome message"]}
    
    def format_node(state):
        resp = state.get("response", "")
        if state.get("agent_used") != "EscalationAgent":
            resp += "\n\n---\n📞 Call (555) 100-2000 | Open Mon–Fri 8AM–6PM"
        return {"response": resp, "processing_log": ["Formatter: done"]}
    
    graph = StateGraph(HealthcareState)
    graph.add_node("planner", full_planner_node)
    graph.add_node("knowledge", full_knowledge_node)
    graph.add_node("scheduling", full_scheduling_node)
    graph.add_node("escalation", full_escalation_node)
    graph.add_node("general", general_node)
    graph.add_node("formatter", format_node)
    graph.set_entry_point("planner")
    graph.add_conditional_edges("planner", route, {"emergency": "escalation", "scheduling": "scheduling", "knowledge": "knowledge", "general": "general"})
    graph.add_edge("knowledge", "formatter")
    graph.add_edge("scheduling", "formatter")
    graph.add_edge("general", "formatter")
    graph.add_edge("escalation", END)
    graph.add_edge("formatter", END)
    app = graph.compile()
    
    test_cases = [
        "I'd like to book an appointment for next Monday",
        "What are the ICU visiting hours?",
        "I'm having chest pains and feel dizzy",
    ]
    
    for message in test_cases:
        print(f"\n{'='*60}")
        print(f"Patient: {message}")
        print("─"*60)
        result = app.invoke({
            "user_message": message,
            "intent": None, "confidence": None,
            "is_urgent": None, "plan_summary": None,
            "response": None, "agent_used": None,
            "processing_log": []
        })
        print(f"[{result['agent_used']}]\n{result['response']}")
        print(f"Log: {' → '.join(result['processing_log'])}")


if __name__ == "__main__":
    # Quick individual API demo
    print("🏥 PART H: External APIs Demo\n")
    
    weather = WeatherAPIClient()
    news = HealthNewsAPIClient()
    
    w = weather.get_current_weather()
    advisory = weather.get_travel_advisory(w)
    print(f"Weather: {w['description']} | {w['temperature_c']}°C")
    print(f"Advisory: {advisory['advisory']}\n")
    
    articles = news.get_health_alerts()
    summary = news.summarize_alerts(articles)
    print(summary)
    
    print("\n" + "─"*55)
    print("Running full integrated system demo...\n")
    run_full_system_demo()
