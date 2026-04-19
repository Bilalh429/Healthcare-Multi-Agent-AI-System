"""
=============================================================
PART G: MCP Server Integration
=============================================================
Connects to two MCP (Model Context Protocol) servers:

  MCP Server 1: Filesystem MCP
    - Reads local hospital policy documents
    - Lists available files in the data directory
    - Simulates what a filesystem MCP server would provide

  MCP Server 2: Google Drive MCP
    - Fetches shared SOPs and consent forms from Drive
    - Simulates reading remote documents from a Google Drive folder

WHY MCP?
MCP is an open standard for connecting AI models to external tools.
Instead of writing custom connectors for every tool, MCP provides
a standardized interface – think of it like USB for AI tool integration.

NOTE: This file simulates MCP behavior locally.
In production, you'd run the actual MCP server processes and 
connect to them via the MCP client SDK.

Real MCP server commands:
  npx @modelcontextprotocol/server-filesystem ./data
  npx @modelcontextprotocol/server-google-drive
=============================================================
"""

import os
import json
from datetime import datetime
from pathlib import Path
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)


# ─────────────────────────────────────────────────────────
# MCP SERVER 1: Filesystem MCP
# ─────────────────────────────────────────────────────────
# The real Filesystem MCP server exposes these tools:
#   - read_file(path)      → file contents
#   - list_directory(path) → list of files
#   - search_files(query)  → matching file paths
#
# We simulate this locally using Python's file I/O.
# ─────────────────────────────────────────────────────────

class FilesystemMCPClient:
    """
    Simulates the Filesystem MCP server.
    In production: connect via mcp.StdioServerParameters to
    'npx @modelcontextprotocol/server-filesystem <root_path>'
    """
    
    def __init__(self, root_path: str = "data"):
        self.root_path = Path(root_path)
        print(f"  [FilesystemMCP] Initialized with root: {self.root_path.resolve()}")
    
    def list_directory(self, subpath: str = ".") -> list[str]:
        """List files in a directory – mirrors MCP list_directory tool."""
        target = self.root_path / subpath
        if not target.exists():
            return []
        
        files = [str(f.relative_to(self.root_path)) for f in target.iterdir() if f.is_file()]
        print(f"  [FilesystemMCP] list_directory('{subpath}') → {files}")
        return files
    
    def read_file(self, filename: str) -> str:
        """Read a file's content – mirrors MCP read_file tool."""
        filepath = self.root_path / filename
        
        if not filepath.exists():
            error = f"File not found: {filename}"
            print(f"  [FilesystemMCP] ERROR: {error}")
            return error
        
        content = filepath.read_text(encoding="utf-8")
        print(f"  [FilesystemMCP] read_file('{filename}') → {len(content)} chars")
        return content
    
    def search_files(self, query: str) -> list[dict]:
        """
        Search file contents for a keyword.
        Returns list of {filename, excerpt} dicts.
        """
        results = []
        query_lower = query.lower()
        
        for filepath in self.root_path.rglob("*.txt"):
            content = filepath.read_text(encoding="utf-8")
            if query_lower in content.lower():
                # Find the first occurrence and return surrounding context
                idx = content.lower().index(query_lower)
                start = max(0, idx - 100)
                end = min(len(content), idx + 200)
                excerpt = content[start:end].strip()
                
                results.append({
                    "filename": filepath.name,
                    "excerpt": excerpt
                })
        
        print(f"  [FilesystemMCP] search_files('{query}') → {len(results)} results")
        return results
    
    def get_metadata(self, filename: str) -> dict:
        """Get file metadata – size, last modified, etc."""
        filepath = self.root_path / filename
        if not filepath.exists():
            return {}
        
        stat = filepath.stat()
        return {
            "filename": filename,
            "size_bytes": stat.st_size,
            "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "extension": filepath.suffix
        }


# ─────────────────────────────────────────────────────────
# MCP SERVER 2: Google Drive MCP
# ─────────────────────────────────────────────────────────
# The real Google Drive MCP server exposes:
#   - search(query)         → list of matching documents
#   - get_file(file_id)     → document content
#   - list_files(folder_id) → files in a folder
#
# We simulate this with a mock Drive containing SOPs.
# ─────────────────────────────────────────────────────────

# Simulated Google Drive documents (in production, these come from the real Drive)
MOCK_DRIVE_DOCUMENTS = {
    "sop_patient_intake": {
        "id": "sop_patient_intake",
        "name": "SOP - Patient Intake Process v3.2.pdf",
        "folder": "Clinical SOPs",
        "last_modified": "2024-11-15",
        "content": """
        STANDARD OPERATING PROCEDURE: PATIENT INTAKE PROCESS
        Version 3.2 | Effective: November 2024

        1. INITIAL GREETING
           Staff must greet patients within 30 seconds of arrival.
           Use the standard greeting: "Welcome to City General. How may I assist you today?"

        2. IDENTITY VERIFICATION
           - Request government-issued photo ID
           - Verify insurance card matches the booking name
           - For minors: verify guardian's ID and relationship

        3. INTAKE FORM COMPLETION
           - Provide digital tablet or paper form
           - Allow 10-15 minutes for completion
           - Review form for completeness before the patient is seated

        4. TRIAGE ASSESSMENT
           - Triage nurse assesses patients within 15 minutes of arrival
           - ESI Level 1-2: Immediate attention (bypass waiting room)
           - ESI Level 3-5: Directed to appropriate waiting area

        5. DOCUMENTATION
           - All intake data entered into EHR within 5 minutes of collection
           - Scan ID and insurance card; attach to patient record
        """
    },
    "sop_emergency_response": {
        "id": "sop_emergency_response",
        "name": "SOP - Emergency Response Protocol.pdf",
        "folder": "Emergency SOPs",
        "last_modified": "2024-10-01",
        "content": """
        STANDARD OPERATING PROCEDURE: EMERGENCY RESPONSE
        Effective: October 2024

        CARDIAC ARREST PROTOCOL
        1. Call code: "Code Blue, [Location]" over PA system
        2. Begin CPR immediately (push hard and fast, 100-120 bpm)
        3. Retrieve AED from nearest station (marked with red cross)
        4. Continue until ACLS team arrives (target < 3 minutes)

        STROKE PROTOCOL (BE-FAST)
        B – Balance lost suddenly
        E – Eyes: sudden vision change
        F – Face drooping
        A – Arm weakness
        S – Speech difficulty
        T – Time to call 911 / activate stroke team

        MASS CASUALTY INCIDENT
        1. Activate MCI plan via overhead announcement
        2. Designate triage area outside main entrance
        3. Four triage categories: Immediate, Delayed, Minor, Deceased
        4. Notify hospital administrator and department heads
        """
    },
    "consent_form_template": {
        "id": "consent_form_template",
        "name": "General Consent Form Template 2024.docx",
        "folder": "Administrative Forms",
        "last_modified": "2024-01-10",
        "content": """
        CITY GENERAL HOSPITAL - GENERAL CONSENT FOR TREATMENT

        I, the undersigned, consent to the following:
        1. Admission and general hospital care
        2. Routine medical and nursing procedures
        3. Emergency treatment if unable to give consent
        4. Release of medical information as required by law

        Patient Rights:
        - Right to refuse treatment
        - Right to privacy and confidentiality
        - Right to access medical records
        - Right to be informed of treatment options

        This form must be signed before any non-emergency treatment begins.
        """
    }
}

class GoogleDriveMCPClient:
    """
    Simulates the Google Drive MCP server.
    In production: authenticate with OAuth2 and connect to
    '@modelcontextprotocol/server-google-drive'
    """
    
    def __init__(self):
        self.documents = MOCK_DRIVE_DOCUMENTS
        print("  [GoogleDriveMCP] Initialized (simulated Drive connection)")
    
    def search(self, query: str) -> list[dict]:
        """Search Drive documents by name or content."""
        results = []
        query_lower = query.lower()
        
        for doc_id, doc in self.documents.items():
            if (query_lower in doc["name"].lower() or 
                query_lower in doc["content"].lower()):
                results.append({
                    "id": doc["id"],
                    "name": doc["name"],
                    "folder": doc["folder"],
                    "last_modified": doc["last_modified"]
                })
        
        print(f"  [GoogleDriveMCP] search('{query}') → {len(results)} results")
        return results
    
    def get_file(self, file_id: str) -> dict:
        """Retrieve a specific document by ID."""
        doc = self.documents.get(file_id)
        if not doc:
            print(f"  [GoogleDriveMCP] ERROR: File ID '{file_id}' not found")
            return {}
        
        print(f"  [GoogleDriveMCP] get_file('{file_id}') → '{doc['name']}'")
        return doc
    
    def list_files(self, folder: str = None) -> list[dict]:
        """List all files, optionally filtered by folder name."""
        files = []
        for doc in self.documents.values():
            if folder is None or folder.lower() in doc["folder"].lower():
                files.append({
                    "id": doc["id"],
                    "name": doc["name"],
                    "folder": doc["folder"]
                })
        
        print(f"  [GoogleDriveMCP] list_files(folder='{folder}') → {len(files)} files")
        return files


# ─────────────────────────────────────────────────────────
# MCP-Augmented Agent
# ─────────────────────────────────────────────────────────

class MCPAugmentedKnowledgeAgent:
    """
    Enhanced Knowledge Agent that uses BOTH MCP servers to retrieve information:
    1. Filesystem MCP for local policy documents
    2. Google Drive MCP for SOPs and official forms
    """
    
    def __init__(self):
        self.fs_mcp = FilesystemMCPClient(root_path="data")
        self.drive_mcp = GoogleDriveMCPClient()
    
    def retrieve_context(self, query: str) -> str:
        """
        Gather context from both MCP sources for a given query.
        Returns combined text for the LLM.
        """
        context_parts = []
        
        # Source 1: Search local files via Filesystem MCP
        print(f"\n  [MCP Retrieval] Searching local files for: '{query}'")
        local_results = self.fs_mcp.search_files(query)
        
        for result in local_results[:2]:   # use top 2 local results
            context_parts.append(f"[Local: {result['filename']}]\n{result['excerpt']}")
        
        # Source 2: Search Google Drive via Drive MCP
        print(f"  [MCP Retrieval] Searching Google Drive for: '{query}'")
        drive_results = self.drive_mcp.search(query)
        
        for result in drive_results[:2]:   # use top 2 Drive results
            doc = self.drive_mcp.get_file(result["id"])
            if doc:
                # Use first 600 chars of the Drive document
                excerpt = doc["content"].strip()[:600]
                context_parts.append(f"[Drive SOP: {doc['name']}]\n{excerpt}")
        
        return "\n\n".join(context_parts) if context_parts else "No relevant documents found."
    
    def answer(self, question: str) -> str:
        """Answer a question using MCP-retrieved context."""
        context = self.retrieve_context(question)
        
        prompt = f"""You are a healthcare administration expert.
Use the following documents retrieved from hospital systems to answer the patient's question.
Be professional, clear, and empathetic.

Retrieved Documents:
{context}

Patient Question: {question}

Answer:"""
        
        response = llm.invoke(prompt)
        return response.content


# ── Demo ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("🏥 PART G: MCP Server Integration Demo\n")
    
    agent = MCPAugmentedKnowledgeAgent()
    
    test_queries = [
        "What happens during patient intake?",
        "What is the stroke response protocol?",
        "What do patients need to sign before treatment?",
        "What are the ICU visiting hours?",
    ]
    
    for query in test_queries:
        print(f"\n{'─'*55}")
        print(f"Patient: {query}")
        answer = agent.answer(query)
        print(f"Answer: {answer}")
