"""
src/graph.py — Wires all nodes and edges into a compiled LangGraph application.

Concept 3:  Edges (sequential add_edge)
Concept 4:  Graph Compiler (StateGraph + compile)
Concept 5:  Entry Point (set_entry_point)
Concept 8:  END Node
Concept 11: Conditional Edges (add_conditional_edges)
Concept 18: Recursion Limits (recursion_limit in compile)
Concept 21: Checkpointer (MemorySaver)
Concept 22: Thread IDs (config passed at runtime)
Concept 23: Breakpoints (interrupt_before)
Concept 25: Time Travel (get_state_history)
Concept 29: Sub-graphs (build_codegen_subgraph)
"""


from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.state import DevBuddyState
from src.nodes import plan_node, architect_node, critic_node, coder_node, save_node
from src.edges import route_after_critic


# ══════════════════════════════════════════════════════════════════════════════
# OPTIONAL: Sub-graph for critic + coder pipeline
# Concept 29: Sub-graphs — compile critic+coder as an independent testable unit
# You can invoke this sub-graph alone in notebooks to test without the full pipeline
# ══════════════════════════════════════════════════════════════════════════════

def build_codegen_subgraph():
    """
    Standalone sub-graph: critic_node → (PASS) coder_node → END
                                      → (FAIL) END  (main graph retries via architect)
    Import and compile this separately in notebooks to test code generation in isolation.
    """
    sub = StateGraph(DevBuddyState)

    sub.add_node("critic_node", critic_node)
    sub.add_node("coder_node", coder_node)

    sub.set_entry_point("critic_node")

    sub.add_conditional_edges(
        "critic_node",
        route_after_critic,
        {
            "architect_node": END,   # exits sub-graph, main graph handles retry
            "coder_node": "coder_node"
        }
    )

    sub.add_edge("coder_node", END)

    return sub.compile()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN GRAPH
# ══════════════════════════════════════════════════════════════════════════════

def build_graph():
    """
    Builds and compiles the full Dev Buddy agent graph.

    Flow:
        plan_node
            ↓  [PAUSE — human reviews file plan]
        architect_node
            ↓  [PAUSE — human reviews spec]
        critic_node
            ↓ PASS or iteration>=3       ↙ FAIL (loops back)
        coder_node
            ↓  [PAUSE — human reviews code]
        save_node
            ↓
           END

    Returns:
        app — compiled LangGraph app ready for invoke/stream calls
    """

    # Concept 4: StateGraph takes the state schema as its type parameter
    # Every node added to this graph must accept and return DevBuddyState fields
    graph = StateGraph(DevBuddyState)

    # ── Add all nodes ──────────────────────────────────────────────────────────
    # Concept 2: Each string label becomes the node's identity in the graph
    graph.add_node("plan_node",      plan_node)
    graph.add_node("architect_node", architect_node)
    graph.add_node("critic_node",    critic_node)
    graph.add_node("coder_node",     coder_node)
    graph.add_node("save_node",      save_node)

    # ── Entry point ────────────────────────────────────────────────────────────
    # Concept 5: First node to run when app.invoke() is called
    graph.set_entry_point("plan_node")

    # ── Sequential edges ───────────────────────────────────────────────────────
    # Concept 3: Direct edges — no branching, always go to next node
    graph.add_edge("plan_node",      "architect_node")
    graph.add_edge("architect_node", "critic_node")
    graph.add_edge("coder_node",     "save_node")

    # Concept 8: END — graph terminates after save_node completes
    graph.add_edge("save_node", END)

    # ── Conditional edge ───────────────────────────────────────────────────────
    # Concept 11: route_after_critic() inspects state and returns a node name string
    # The dict maps possible return values → actual node names in the graph
    graph.add_conditional_edges(
        "critic_node",          # source node
        route_after_critic,     # routing function from edges.py
        {
            "architect_node": "architect_node",   # FAIL → loop back
            "coder_node":     "coder_node"         # PASS → proceed
        }
    )

    # ── Checkpointer ──────────────────────────────────────────────────────────
    # Concept 21: MemorySaver stores every node's output in memory after each step.
    # Required for breakpoints to work — without this, interrupt_before has no effect.
    # For persistence across restarts, swap with SqliteSaver or PostgresSaver.
    memory = MemorySaver()

    # ── Compile ────────────────────────────────────────────────────────────────
    # Concept 23: interrupt_before — graph PAUSES before these nodes.
    #   The graph saves state to checkpointer and returns control to caller.
    #   Resume by calling app.invoke(None, config) with the same thread_id.
    #
    # Concept 18: recursion_limit — hard cap on total node executions per run.
    #   12 = 5 nodes + up to 3 critic loops (3×2 nodes) + buffer
    app = graph.compile(
        checkpointer=memory,
        #interrupt_before=["architect_node", "coder_node", "save_node"],
        #recursion_limit=12
    )

    return app