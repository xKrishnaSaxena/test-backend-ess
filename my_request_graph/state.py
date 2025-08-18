import json
from typing import Annotated, TypedDict, Optional, Dict, Any
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
    task_id: Optional[str]
    company_id: Optional[str]
    employee_id: Optional[str]
    language: str
    action: Optional[str]
    current_step: Optional[str]
    decision_type: Optional[str]
    widget: Optional[Dict[str, Any]]
    reason: Optional[str]
    user_id: Optional[str]
    token: Optional[str]

    available_leave_types: Optional[list]
    applicationFormId: Optional[str]
    selected_leave_type: Optional[Dict[str, Any]]
    start_date: Optional[str]
    end_date: Optional[str]
    calendar_data: Optional[list]
    restriction_data: Optional[Dict[str, Any]]
    applied_days: Optional[int]
    documents: Optional[list]
    rejoining_date_iso: Optional[str]
    annual_leave_details: Optional[Dict[str, Any]]
    is_error: Optional[bool]
    client_annualVacationRuleKSA: Optional[Dict[str, Any]]
    client_uploadFileIfLeaveExceeds: Optional[Dict[str, Any]]
    client_isRejoiningConfirmationRequired: Optional[bool]
