from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages


class DevBuddyState(TypedDict):
    messages: Annotated[list, add_messages]
    user_prompt: str
    file_plan: list[dict]
    file_specs: list[dict]
    critique: str
    iteration: int
    human_feedback: Optional[str]
    generated_files: dict[str, str]
    task_type: str