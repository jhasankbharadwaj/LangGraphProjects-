def route_after_critic(state):
    """
    Routes after critic node.
    If critique starts with 'PASS' or iteration >= 3, proceed to coder.
    Else loop back to architect.
    """
    critique = state.get("critique", "")
    iteration = state.get("iteration", 0)
    
    if critique.startswith("PASS") or iteration >= 3:
        return "coder_node"
    return "architect_node"
