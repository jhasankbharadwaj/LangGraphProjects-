"""
src/nodes.py — All 5 agent nodes. Each takes state, returns partial state update.

Concept 2: Nodes (pure functions)
Concept 6: ChatGroq (LLM calls)
Concept 10: Tool Calling (Tavily web search)
Concept 14: System Prompts
Concept 17: Error Handling
"""

import os
import json
import re
from dotenv import load_dotenv
#from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from src.state import DevBuddyState

load_dotenv()

# ══════════════════════════════════════════════════════════════════════════════
# LLM SETUP
# ══════════════════════════════════════════════════════════════════════════════


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7,
    max_tokens=4096  # Increased to prevent JSON truncation
)
# Use Groq (ultra-fast inference). Swappable.
# llm = ChatOpenAI(
#     model="grok-3",
#     api_key=os.getenv("XAI_API_KEY", "dummy_key_to_avoid_import_error"),
#     base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"),
#     temperature=0.7
# )

# Tavily searches web for best practices
search_tool = TavilySearchResults(max_results=3)

# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

PLANNER_SYSTEM = """You are a senior software architect planning a codebase.
Given a project description, produce a JSON array of files needed.
Each item: {filename, purpose, dependencies}.
Return ONLY valid JSON. No markdown, no explanation."""

ARCHITECT_SYSTEM = """You are a senior engineer writing specifications.
For each file, write a detailed spec with:
- Exact functions/classes to implement
- Input/output types
- Dependencies and imports
- Edge cases
- Security considerations
Return a JSON array. Each: {filename, spec_text, functions_list}."""

CRITIC_SYSTEM = """You are a strict QA engineer reviewing specs.
Check for: missing error handling, unclear contracts, security issues, incomplete edge cases.
Reply with EXACTLY one of:
  PASS
  FAIL: [one sentence reason]
Nothing else."""

CODER_SYSTEM = """You are an expert Python developer writing production code.
Write complete, working code for the file described in the spec.
Include all imports, error handling, docstrings.
Return ONLY the code. No explanation, no markdown fences."""

# ══════════════════════════════════════════════════════════════════════════════
# NODE 1: PLANNER — Searches web, creates file list
# ══════════════════════════════════════════════════════════════════════════════

def plan_node(state: DevBuddyState) -> dict:
    """Reads user prompt, searches Tavily for best practices, calls LLM to produce file_plan."""
    prompt = state["user_prompt"]
    
    search_results = search_tool.invoke(f"{prompt} best practices folder structure")
    context = "\n".join([r["content"] for r in search_results[:2]])
    
    response = llm.invoke([
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=f"Project: {prompt}\n\nContext from web:\n{context}")
    ])
    
    text = response.content
    text = re.sub(r'```(?:json)?', '', text).strip()
    match = re.search(r'\[.*\]', text, re.DOTALL)
    try:
        file_plan = json.loads(match.group()) if match else []
        messages = [AIMessage(content=f"Plan: {len(file_plan)} files")]
    except json.JSONDecodeError as e:
        file_plan = []
        messages = [AIMessage(content=f"Error parsing planner JSON: {e}")]
    
    return {
        "messages": messages,
        "file_plan": file_plan,
    }

# ══════════════════════════════════════════════════════════════════════════════
# NODE 2: ARCHITECT — Writes detailed spec for each file
# ══════════════════════════════════════════════════════════════════════════════

def architect_node(state: DevBuddyState) -> dict:
    """Reads file_plan, incorporates human_feedback if present, writes detailed specs."""
    plan = state["file_plan"]
    feedback = state.get("human_feedback", "")
    feedback_text = f"\nHuman feedback to address: {feedback}" if feedback else ""
    
    response = llm.invoke([
        SystemMessage(content=ARCHITECT_SYSTEM),
        HumanMessage(content=f"Files to spec:\n{json.dumps(plan)}{feedback_text}")
    ])
    
    text = response.content
    text = re.sub(r'```(?:json)?', '', text).strip()
    match = re.search(r'\[.*\]', text, re.DOTALL)
    try:
        specs = json.loads(match.group()) if match else []
        messages = [AIMessage(content="Architecture spec complete")]
    except json.JSONDecodeError as e:
        specs = []
        messages = [AIMessage(content=f"Error parsing architecture JSON (output was likely truncated by token limits): {e}")]
    
    return {
        "messages": messages,
        "file_specs": specs,
        "human_feedback": None,
        "iteration": 0,
    }

# ══════════════════════════════════════════════════════════════════════════════
# NODE 3: CRITIC — Reviews specs for quality, loops back if FAIL
# ══════════════════════════════════════════════════════════════════════════════

def critic_node(state: DevBuddyState) -> dict:
    """Reviews file_specs. Returns PASS or FAIL. Increments iteration counter."""
    specs = state["file_specs"]
    current_iter = state.get("iteration", 0)
    
    try:
        response = llm.invoke([
            SystemMessage(content=CRITIC_SYSTEM),
            HumanMessage(content=json.dumps(specs))
        ])
        critique = response.content.strip()
    except Exception as e:
        critique = f"FAIL: LLM error — {str(e)[:100]}"
    
    return {
        "messages": [AIMessage(content=f"Critic: {critique}")],
        "critique": critique,
        "iteration": current_iter + 1,
    }

# ══════════════════════════════════════════════════════════════════════════════
# NODE 4: CODER — Generates all files, streams tokens live
# ══════════════════════════════════════════════════════════════════════════════

def coder_node(state: DevBuddyState) -> dict:
    """Generates complete code for each file using streaming (live token output)."""
    specs = state["file_specs"]
    generated = {}
    
    for spec in specs:
        filename = spec["filename"]
        spec_text = spec["spec_text"]
        
        full_code = ""
        for chunk in llm.stream([
            SystemMessage(content=CODER_SYSTEM),
            HumanMessage(content=f"Filename: {filename}\nSpec:\n{spec_text}")
        ]):
            full_code += chunk.content
        
        generated[filename] = full_code
    
    return {
        "messages": [AIMessage(content=f"Generated {len(generated)} files")],
        "generated_files": generated,
    }

# ══════════════════════════════════════════════════════════════════════════════
# NODE 5: SAVER — Writes files to disk (only after human approval)
# ══════════════════════════════════════════════════════════════════════════════

def save_node(state: DevBuddyState) -> dict:
    """Writes all generated_files to /generated folder after human approval."""
    files = state.get("generated_files", {})
    os.makedirs("generated", exist_ok=True)
    
    for filename, code_str in files.items():
        filepath = os.path.join("generated", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            f.write(code_str)
    
    return {
        "messages": [AIMessage(content=f"Saved {len(files)} files to /generated")]
    }