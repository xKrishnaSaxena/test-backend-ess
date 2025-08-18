import os
import logging
import json
from typing import Optional, Dict, Any, List

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from fastapi import HTTPException

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pathlib import Path
from config.llm_config import llm
from team_approve_graph.utils.task_api_utils import fetch_task_raw, perform_workflow_action
from team_approve_graph.utils.constants import WORKFLOW_ACTION_MAP
from team_approve_graph.utils.helper_functions import extract_task_data
from team_approve_graph.state import State
from config.translations_config import load_translations


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


translations = load_translations()

def fetch_task_data(
    task_id: str,
    company_id: str,
    language: str,
    token: str,
) -> Dict[str, Any]:
    """
    Fetch task data, returning either:
    """
    try:
        raw = fetch_task_raw(task_id, company_id, token)
    except HTTPException:
        logger.error(
            f"Error fetching task data for task={task_id}, "
            f"company={company_id}: upstream service error"
        )
        return {"error": True}

    extracted = extract_task_data(raw, language, translations)
    return {"extracted": extracted, "raw": raw}

def extract_decision_ai(text: str, language: str = "en", available_actions: List[str] = None) -> Optional[str]:
    """Extract decision intent based on available actions."""
    if available_actions is None:
        available_actions = ["approve", "reject", "send_back"]
    actions_str = ", ".join(available_actions)
    system_msg = SystemMessage(content=f"Determine if the user wants to perform one of these actions: {actions_str}. Return one word: {', '.join(available_actions)}, or none")
    human_msg = HumanMessage(content=text)
    response = llm.invoke([system_msg, human_msg]).content.strip().lower()
    return response if response in available_actions else None

def analyzer(state: State) -> State:
    """Determine intent and route, using dynamic actions, with API‑failure fallback."""
    if state.get("current_step") == "collect_response":
        logger.info(f"Continuing decision flow, step: {state['current_step']}")
        return {**state, "action": state["decision_type"]}

    last_msg = state["messages"][-1].content.strip()
    logger.info(f"Analyzer received: {last_msg}")

    task_data = fetch_task_data(state["task_id"], state["company_id"], state["language"],state["token"])
    if task_data.get("error"):
        language = state.get("language", "en")
        translations_arr = translations.get(language, translations["en"])
        t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
        user_msg = t.get(
            "fetch_error",
            "Sorry, I’m having trouble retrieving the task details right now."
        )
        widget = {
            "type": "card",
            "status": "error",
            "title": user_msg,
            "message": '👉 Please try again later'
        }
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=user_msg)],
            "widget": widget,
            "action": None,
            "current_step": None
        }

    current_timeline = next(
        (tl for tl in task_data["raw"]["approvalTimeLines"]
         if tl["approver"]["userId"] == state["user_id"] and tl["isCurrent"]),
        None
    )
    available_actions = (
        [WORKFLOW_ACTION_MAP.get(code, "unknown") for code in current_timeline["workflowActions"]]
        if current_timeline else ["approve", "reject", "send_back"]
    )

    decision = extract_decision_ai(last_msg, state["language"], available_actions)
    if decision:
        logger.info(f"Decision detected: {decision}")
        return {
            **state,
            "action": decision,
            "decision_type": decision,
            "current_step": "start",
            "widget": None,
            "available_actions": available_actions
        }

    conversation_history = "\n".join(
        f"{'Supervisor' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in state["messages"]
    )
    system = SystemMessage(content=(
        "You are an intent classifier. Given the user's current message and the conversation history, "
        "determine if the message is related to task management, leave requests, status, approvals, or any "
        "details about the leave request such as duration, leave type, Document, Date, or reason.\n"
        "If it is, respond with 'task_related'.\n"
        "If it is about applying for a leave or unrelated topics (e.g., general questions like weather), "
        "respond with 'out_of_scope'.\n"
        "If the user requests any personal information about other approvers beyond their name and designation, "
        "reply with 'out_of_scope'.\n"
        "Use the conversation history to maintain context.\n"
        "Respond with exactly one of: task_related or out_of_scope"
    ))
    human = HumanMessage(content=f"History:\n{conversation_history}\n\nMessage: {last_msg}")
    intent = llm.invoke([system, human]).content.strip().lower()
    intent = "task_related" if intent == "task_related" else "out_of_scope"
    logger.info(f"Intent classified as: {intent}")

    return {
        **state,
        "action": intent,
        "available_actions": available_actions
    }

from fastapi import HTTPException

def decision_making(state: State) -> State:
    """Handle decision-making dynamically based on action."""
    step = state.get("current_step", "start")
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    task_data = fetch_task_data(
        state["task_id"],
        state["company_id"],
        language,
        state["token"]
    )
    emp_name = task_data["extracted"].get("full-name", "N/A")
    action = state["decision_type"]
    user_id = state["user_id"]

    current_timeline = next(
        (tl for tl in task_data["raw"]["approvalTimeLines"]
         if tl["approver"]["userId"] == user_id and tl["isCurrent"]),
        None
    )
    if not current_timeline:
        return {
            **state,
            "messages": state["messages"] + [
                AIMessage(content=t.get("not_current_approver", "You are not the current approver."))
            ],
            "widget": None,
            "action": None
        }

    available_actions = [
        WORKFLOW_ACTION_MAP.get(code, "unknown")
        for code in current_timeline["workflowActions"]
    ]
    if action not in available_actions:
        return {
            **state,
            "messages": state["messages"] + [
                AIMessage(content=t.get("action_not_allowed", "Action '{action}' not allowed.").format(action=action))
            ],
            "widget": None,
            "action": None
        }

    if step == "collect_response":
        response_text = state["messages"][-1].content.strip()
        parts = [p.strip() for p in response_text.split(",", 1)]
        confirmation = parts[0].lower()
        reason = parts[1] if len(parts) > 1 else None

        if confirmation in ["yes", "نعم"]:
            workflow_action_code = next(
                key for key, value in WORKFLOW_ACTION_MAP.items() if value == action
            )
            try:
                result = perform_workflow_action(
                    task_id=state["task_id"],
                    company_id=state["company_id"],
                    workflow_action=workflow_action_code,
                    comments=reason,
                    token=state["token"],
                )
            except HTTPException as exc:
                error_msg = exc.detail or f"HTTP error {exc.status_code}"
                widget = {
                    "type": "card",
                    "status": "error",
                    "title": error_msg,
                    "message": "👉 Please try again later."
                }
                return {
                    **state,
                    "messages": state["messages"] + [AIMessage(content=f"Error: {error_msg}")],
                    "widget": widget,
                    "current_step": None,
                    "action": None,
                }

            if not result.get("isSuccess", True) or result.get("errors"):
                error_msg = result.get("message") or "; ".join(result.get("errors", []))
                widget = {
                    "type": "card",
                    "status": "error",
                    "title": error_msg,
                    "message": "👉 Please try again later."
                }
                return {
                    **state,
                    "messages": state["messages"] + [AIMessage(content=f"Error: {error_msg}")],
                    "widget": widget,
                    "current_step": None,
                    "action": None,
                }

            
            return {
                **state,
                "current_step": "complete",
                "reason": reason
            }

        elif confirmation in ["no", "لا"]:
            cancel_msg = f"{action.capitalize()} cancelled."
            widget = {
                "type": "card",
                "status": "error",
                "title": "Cancelled",
                "message": "Operation cancelled."
            }
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=cancel_msg)],
                "current_step": None,
                "decision_type": None,
                "widget": widget,
                "action": None
            }

        else:
            reask_msg = "Please respond with 'yes' or 'no', optionally with a reason."
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=reask_msg)],
                "current_step": "collect_response",
                "widget": state.get("widget")
            }

    if step == "start":
        question = t[f"{action}_confirmation"].format(emp_name=emp_name)
        require_reason = action in ["reject", "send_back"]

        widget = {
            "confirmation": {
                "type": "confirmation",
                "title": t.get(f"confirm_{action}_title", f"Confirm {action.capitalize()}"),
                "message": t.get(f"confirm_{action}_message", f"Do you want to {action} this request?"),
                "options": [
                    {"label": t.get("yes", "Yes"), "value": "yes"},
                    {"label": t.get("no", "No"), "value": "no"}
                ]
            },
            "reason_input": {
                "type": "reason_input",
                "title": t.get(f"{action}_reason_title", f"{action.capitalize()} Reason"),
                "placeholder": t.get(f"{action}_reason_placeholder", "Enter the reason..."),
                "required": require_reason  
            }
        }
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=question)],
            "current_step": "collect_response",
            "widget": widget
        }

    return state


def decision_human(state: State) -> State:
    """Wait for human input."""
    return state

def decision_complete(state: State) -> State:
    """Finalize decision."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    action = state["decision_type"]
    reason = state.get("reason", "")
    task_data = fetch_task_data(state["task_id"], state["company_id"], language,state["token"])
    emp_name = task_data["extracted"].get("full-name", "N/A")
    final_msg = t.get(f"{action}_complete_with_reason", f"{action.capitalize()} complete.").format(reason=reason) if reason else t.get(f"{action}_complete", f"{action.capitalize()} complete.")
    widget = {
        "type": "card",
        "status": action,
        "title": t.get(f"{action}_success_title", f"{action.capitalize()} Successful").format(emp_name=emp_name),
        "message": t.get(f"{action}_success_message", f"Request {action}d successfully.")
    }
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=final_msg)],
        "current_step": None,
        "decision_type": None,
        "action": None,
        "widget": widget,
        "reason": None
    }

def task_agent(state: State) -> State:
    """Handle task-related queries."""
    task_id, company_id, language = state.get("task_id"), state.get("company_id"), state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    if not task_id or not company_id:
        return {**state, "messages": state["messages"] + [AIMessage(content=t["provide_task_company_id"])], "widget": None, "action": None}
    try:
        task_data = fetch_task_data(task_id, company_id, language,state["token"])
        user_question = state["messages"][-1].content.strip()
        conversation_history = "\n".join(f"{'Supervisor' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}" for m in state["messages"])
        approvers = task_data["extracted"]["approvers"]
        current_step = next((app for app in approvers if app["is_current"]), None)
        if current_step:
            current_serial = current_step["step"]
            current_approval_stage = current_serial - 1
            total_stages = task_data["extracted"]["total-approval-stages"]
            all_approvers_str = "\n".join([f"- Stage {app['step'] - 1}: {app['name']} ({app['designation']}) - {'Current' if app['is_current'] else app['status']}" for app in approvers if app["step"] > 1])
            previous_approvers_str = "\n".join([f"- Stage {app['step'] - 1}: {app['name']} ({app['designation']})" for app in approvers if app["step"] < current_serial and app["status"] == "Completed"]) or "None"
            future_approvers_str = "\n".join([f"- Stage {app['step'] - 1}: {app['name']} ({app['designation']})" for app in approvers if app["step"] > current_serial]) or "None"
            prompt = f"""
You are assisting the approver for the current stage of a leave request approval process. Based on the following information and the supervisor's question, provide a concise, professional answer that directly addresses the question. Use the conversation history to maintain context and coherence.

**Important**: 
- Respond in {'English' if language == 'en' else 'Arabic'}
- You are an AI assistant helping the approver, not the approver yourself
- When referring to approval decisions, use "your approval" not "my approval"

Conversation history:
{conversation_history}
Supervisor's current question: {user_question}
Leave request information:
- Employee: {task_data['extracted']['full-name']} ({task_data['extracted']['employee-code-designation']})
- Task Type: {task_data['extracted']['type']}
- Overall Status: {task_data['extracted']['overall-status']}
- Leave-Type: {task_data['extracted']['leave-type']}
- Pay-Type: {task_data["extracted"]["pay-type"]}
- Leave-Period: {task_data["extracted"]["leave-period"]}
- Total-Duration: {task_data["extracted"]["total-duration"]}
- Resumption-Date: {task_data["extracted"]["resumption-date"]}
- Application-Submitted: {task_data["extracted"]["application-submitted"]}
- Reason: {task_data["extracted"]["reason"]}
- Documents: {task_data["extracted"]["documents"]}

Approval process:
- Total approval stages: {total_stages}
- Current stage: {current_approval_stage}
- Your role: You are the approver for stage {current_approval_stage}
- Status: {current_step['status']}
- All approvers:
{all_approvers_str}
- Previous approvers:
{previous_approvers_str}
- Future approvers:
{future_approvers_str}

Please provide a natural, user-friendly response that directly answers the supervisor's question with a professional tone. Remember that you are assisting the approver, so refer to their decisions and actions appropriately.
"""
          
            response = llm.invoke([HumanMessage(content=prompt)]).content.strip()
            return {**state, "messages": state["messages"] + [AIMessage(content=response)], "widget": None, "action": None}
        return {**state, "messages": state["messages"] + [AIMessage(content=t["apprv_no_current_step"])], "widget": None, "action": None}
    except Exception as e:
        logger.error(f"Error: {e}")
        return {**state, "messages": state["messages"] + [AIMessage(content=t["apprv_retrieval_error"])], "widget": None, "action": None}

def out_of_scope_agent(state: State) -> State:
    """Handle out-of-scope queries, but only preserve real errors."""
    w = state.get("widget") or {}

    if w.get("status") == "error" and w.get("message", "").startswith("👉"):
        return state

    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    return {
        **state,
        "messages": state["messages"] + [ AIMessage(content=t["out_of_scope"]) ],
        "widget": None,
        "action": None
    }



builder = StateGraph(State)
builder.add_node("analyzer", analyzer)
builder.add_node("task_agent", task_agent)
builder.add_node("out_of_scope_agent", out_of_scope_agent)
builder.add_node("decision_making", decision_making)
builder.add_node("decision_human", decision_human)
builder.add_node("decision_complete", decision_complete)
builder.set_entry_point("analyzer")

def route_analyzer(state: State) -> str:
    action = state.get("action", "out_of_scope")
    if action == "task_related":
        return "task_agent"
    elif action in state.get("available_actions", []):
        return "decision_making"
    return "out_of_scope_agent"

builder.add_conditional_edges("analyzer", route_analyzer, {"task_agent": "task_agent", "out_of_scope_agent": "out_of_scope_agent", "decision_making": "decision_making"})
builder.add_edge("task_agent", END)
builder.add_edge("out_of_scope_agent", END)

def route_decision_making(state: State) -> str:
    current_step = state.get("current_step")
    if current_step == "collect_response":
        return "decision_human"
    elif current_step == "complete":
        return "decision_complete"
    return END

builder.add_conditional_edges("decision_making", route_decision_making, {"decision_human": "decision_human", "decision_complete": "decision_complete", END: END})
builder.add_edge("decision_human", "decision_making")
builder.add_edge("decision_complete", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory, interrupt_after=["decision_human"])