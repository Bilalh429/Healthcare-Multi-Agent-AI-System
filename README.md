# Healthcare Administration Multi-Agent AI System

## Part A: Use Case Definition

### Problem Statement
Hospital administrative staff are overwhelmed with repetitive patient queries, policy lookups,
appointment scheduling, and escalation decisions. This system automates those workflows using
a coordinated multi-agent AI pipeline.

### End Users
- Hospital front-desk staff
- Patients submitting queries via a chat interface
- Administrative managers monitoring escalations

### Agent Roles
| Agent | Responsibility |
|-------|---------------|
| Planner Agent | Understands the user's intent, routes to the correct specialist agent |
| Knowledge Agent | Retrieves answers from hospital policy PDFs and medical FAQs via RAG |
| Scheduling Agent | Checks appointment availability using an external Calendar API |
| Escalation Agent | Flags urgent cases (e.g., emergency symptoms) and alerts staff |

### MCP Servers Used
1. **Filesystem MCP** – reads local hospital policy documents (.txt, .pdf, .md)
2. **Google Drive MCP** – fetches shared department SOPs and patient consent forms

### External APIs Used
1. **Weather API** (OpenWeatherMap) – checks weather for patient travel advisories
2. **News API** – surfaces any active health alerts or disease outbreak news in the region

### Data Sources
1. **Local** – `data/hospital_policies.txt`, `data/medical_faqs.txt` (chunked into vector DB)
2. **Remote** – Google Drive folder with SOP documents

### LangGraph Controls the Workflow By:
- State machine with nodes for each agent
- Conditional edges: if intent == "urgent" → Escalation Agent
- If intent == "schedule" → Scheduling Agent
- If intent == "policy/faq" → Knowledge Agent
- Final node assembles and returns the response
