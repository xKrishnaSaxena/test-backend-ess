from typing import TypedDict, Optional, Dict, Any, List
from langgraph.graph.message import add_messages
from typing import Annotated

class State(TypedDict):
    messages: Annotated[list, add_messages]
    task_id: Optional[str]
    company_id: Optional[str]
    language: str
    action: Optional[str]
    current_step: Optional[str]
    decision_type: Optional[str]
    widget: Optional[Dict[str, Any]]
    reason: Optional[str]
    user_id: str
    available_actions: Optional[List[str]]
    token: Optional[str]