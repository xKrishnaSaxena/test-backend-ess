import os
import logging
import json
import requests
from typing import  Optional, Dict, Any
from datetime import datetime, timedelta
import re


from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pathlib import Path
from my_request_graph.utils.leave_api_utils import (
        fetch_leave_types,
        fetch_calendar,
        fetch_restriction,
        submit_leave_application 
    )
from my_request_graph.utils.helper_functions import format_calendar,fetch_data,map_leave_types,extract_task_data
from config.llm_config import llm
from my_request_graph.state import State
from my_request_graph.utils.task_api_utils import (
    post_task_action,
    get_task_approval_data
)
from config.translations_config import load_translations


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)




translations = load_translations()

def perform_workflow_action(
    task_id: str,
    company_id: str,
    workflow_action: int,
    comments: str = "",
    token: str = ""
) -> Dict[str, Any]:
    bearer = token if token.lower().startswith("bearer ") else f"Bearer {token}"
    return post_task_action(task_id, company_id, workflow_action, comments, bearer)
    
from fastapi import HTTPException

def handle_workflow_action(state: State, action_code: int, action_name: str, reason: str) -> State:
    """Handle workflow actions with error checking for API calls."""
    try:
        result = perform_workflow_action(
            state["task_id"],
            state["company_id"],
            action_code,
            reason,
            token=state["token"]
        )
    except HTTPException as exc:
        error_msg = str(exc.detail) if exc.detail else f"HTTP error {exc.status_code}"
        widget = {
            "type": "card",
            "status": "error",
            "title": error_msg,
            "message": "👉 Please try again later."
        }
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=f"Error: {error_msg}")],
            "current_step": None,
            "decision_type": None,
            "action": None,
            "widget": widget,
            "reason": None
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
            "current_step": None,
            "decision_type": None,
            "action": None,
            "widget": widget,
            "reason": None
        }

    
    return {
        **state,
        "reason": reason,
        "current_step": "complete"
    }


def fetch_task_data(
    task_id: str,
    company_id: str,
    language: str,
    token: str
) -> Dict[str, Any]:
    bearer = token if token.lower().startswith("bearer ") else f"Bearer {token}"
    raw = get_task_approval_data(task_id, company_id, bearer)
    return extract_task_data(raw, translations, language)

def validate_user_action(state: State, task_data: Dict[str, Any]) -> Optional[str]:
    """Validate if the user can perform an action based on their role and request state."""
    user_id = state["user_id"]
    created_by = task_data.get("createdBy", {})
    
    if not created_by or "userId" not in created_by:
        return "Unable to determine the initiator of this leave request."
    
    initiator_id = created_by["userId"]
    if user_id != initiator_id:
        return "You are not authorized to perform actions on this leave request."

    pending_at = task_data.get("pendingAt")
    if pending_at is None:
        return "withdraw"
    else:
        return "cancel"

def analyzer(state: State) -> State:
    """Classify the user's message intent using conversation history."""
  
    # ——— 0) If we just showed the overlap‐error restart prompt, force reinitiation ———
    if state.get("decision_type") == "reinitiate" and state.get("current_step") == "error_restart":
        logger.info("Analyzer: restarting reinitiation after overlap error")
        return {
            **state,
            "action": "reinitiate"
        }

    # ——— 1) Continue in‐flight reinitiation steps ———
    if state.get("decision_type") == "reinitiate" and state.get("current_step") in [
        "start",
        "collect_combined_input",
        "collect_reason_and_document",
        "collect_annual_leave_details",
        "confirm_application",
    ]:
        logger.info(f"Analyzer: Continuing reinitiate flow, current step: {state['current_step']}")
        return {
            **state,
            "action": "reinitiate"
        }

    # ——— 2) Existing guard for cancel/withdraw confirmation ———
    if state.get("decision_type") in ["cancel", "withdraw"] and state.get("current_step") == "collect_response":
        logger.info(f"Analyzer: Continuing {state['decision_type']} flow, current step: {state['current_step']}")
        return {
            "messages": state["messages"],
            "task_id": state.get("task_id"),
            "company_id": state.get("company_id"),
            "language": state.get("language", "en"),
            "action": state["decision_type"],
            "user_id": state.get("user_id"),
            "token": state.get("token")
        }

    # ——— 3) Otherwise, actually classify the user’s intent ———
    last_msg = state["messages"][-1].content.strip()
    logger.info(f"Analyzer received: {last_msg}")

    conversation_history = "\n".join(
        f"{'Employee' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in state["messages"]
    )

    system = SystemMessage(
        content=(
            "Determine the user's intent based on their message and conversation history.\n"
            "- If the user wants to cancel the current flow or leave request example 'cancel', respond with 'cancel_request'.\n"
            "- If the user wants to withdraw the leave request example 'withdraw', respond with 'withdraw_request'.\n"
            "- If the user wants to reinitiate the leave request example 'reinitiate', respond with 'reinitiate_request'.\n"
            "- If the message is related to task management, leave requests, status, approvals, or details about the leave request, respond with 'task_related'.\n"
            "- For other topics, respond with 'out_of_scope'.\n"
            "Use the conversation history to maintain context."
        )
    )
    human = HumanMessage(
        content=f"""
        Conversation history:
        {conversation_history}

        User's current message: {last_msg}
        """
    )
    try:
        intent = llm.invoke([system, human]).content.strip().lower()
        logger.info(f"Analyzer classified intent as: {intent}")
    except Exception as e:
        logger.error(f"Failed to classify intent: {e}")
        error_msg = "Unable to process your request due to a technical issue."
        widget = {
            "type": "card",
            "status": "error",
            "title": "Operation could not be completed due to a technical issue.",
            "message": "👉 Please try again later."
        }
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=error_msg)],
            "action": "error",
            "widget": widget
        }

    # ——— 4) If they want cancel/withdraw/reinitiate, branch into those flows ———
    if intent in ["cancel_request", "withdraw_request", "reinitiate_request"]:
        task_id = state.get("task_id")
        company_id = state.get("company_id")
        language = state.get("language", "en")
        action = intent.split("_")[0]  

        raw = state["token"]
        bearer = raw if raw.lower().startswith("bearer ") else f"Bearer {raw}"

        try:
            task_data = fetch_task_data(task_id, company_id, language, bearer)
        except Exception as e:
            logger.error(f"Failed to fetch task data: {e}")
            error_msg = "Unable to process your request due to an API error."
            widget = {
                "type": "card",
                "status": "error",
                "title": "Operation could not be completed due to a technical issue.",
                "message": "👉 Please try again later."
            }
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=error_msg)],
                "action": "error",
                "widget": widget
            }

        # reinitiate has its own special checks
        if action == "reinitiate":
            # 1) must be the original requester
            timelines = task_data.get("approvalTimeLines", [])
            if not timelines or timelines[0]["approver"]["userId"] != state["user_id"]:
                return {
                    **state,
                    "messages": state["messages"] + [AIMessage(content="You are not authorized to reinitiate this leave request.")],
                    "action": "error"
                }

            # 2) at least one approver must have status 6
            if not any(t["workflowTaskStatus"] == 6 for t in timelines):
                return {
                    **state,
                    "messages": state["messages"] + [AIMessage(content="You cannot reinitiate this leave request at this stage.")],
                    "action": "error"
                }

            return {
                **state,
                "action": "reinitiate",
                "decision_type": "reinitiate",
                "current_step": "start",
                "widget": None,
                "reason": None
            }

        # otherwise cancel/withdraw use shared validator + start
        try:
            allowed = validate_user_action(state, task_data)
        except Exception as e:
            logger.error(f"Failed to validate user action: {e}")
            error_msg = "Unable to process your request due to an API error."
            widget = {
                "type": "card",
                "status": "error",
                "title": "Operation could not be completed due to a technical issue.",
                "message": "👉 Please try again later."
            }
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=error_msg)],
                "action": "error",
                "widget": widget
            }

        if isinstance(allowed, str) and allowed.startswith("You are not authorized"):
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=allowed)],
                "action": "error"
            }
        if allowed != action:
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=f"You can only perform the '{allowed}' action at this stage.")],
                "action": "error"
            }

        return {
            **state,
            "action": action,
            "decision_type": action,
            "current_step": "start",
            "widget": None,
            "reason": None
        }

    # ——— 5) task-related or out-of-scope ———
    if intent == "task_related":
        return {**state, "action": "task_related"}
    return {**state, "action": "out_of_scope"}


def task_agent(state: State) -> State:
    """Handle task-related queries from the employee's perspective."""
    
    task_id = state.get("task_id")
    company_id = state.get("company_id")
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    
    if not task_id or not company_id:
        error_msg = t["provide_task_company_id"]
        return {
            "messages": state["messages"] + [AIMessage(content=error_msg)],
            "task_id": task_id,
            "company_id": company_id,
            "language": language,
            "action": None,
            "user_id": state.get("user_id"),
            "token": state.get("token")
        }
    
    try:
        raw = state["token"]
        bearer = raw if raw.lower().startswith("bearer ") else f"Bearer {raw}"
        extracted_data = fetch_task_data(task_id, company_id, language, bearer)

        user_question = state["messages"][-1].content.strip()
        conversation_history = "\n".join(
            f"{'Employee' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in state["messages"]
        )
        
        approvers = extracted_data.get("approvers", [])
        current_step = next((app for app in approvers if app["is_current"]), None)
        
        if current_step:
            current_serial = current_step["step"]
            current_approval_stage = current_serial - 1
            total_stages = extracted_data.get("total-approval-stages", 0)
            
            all_approvers = [app for app in approvers if app["step"] > 1]
            all_approvers_str = "\n".join([
                f"- Stage {app['step'] - 1}: {app['name']} ({app['designation']}) - {'Currently pending' if app['is_current'] else app['status']}"
                for app in all_approvers
            ])
            
            previous_approvers = [app for app in approvers if app["step"] < current_serial and app["step"] > 1 and app["status"] == "Completed"]
            previous_approvers_str = "\n".join([
                f"- Stage {app['step'] - 1}: {app['name']} ({app['designation']}) - Approved"
                for app in previous_approvers
            ]) if previous_approvers else "None"
            
            future_approvers = [app for app in approvers if app["step"] > current_serial]
            future_approvers_str = "\n".join([
                f"- Stage {app['step'] - 1}: {app['name']} ({app['designation']})"
                for app in future_approvers
            ]) if future_approvers else "None"
            
            is_final_str = " (final stage)" if current_step["is_final"] else ""
            
            prompt = f"""
You are an AI assistant helping an employee track their leave request approval status. Based on the following information and the employee's question, provide a concise, professional answer that directly addresses their question. Use the conversation history to maintain context and coherence.

**Important**: 
- Respond only in {'English' if language == 'en' else 'Arabic'}
- You are helping the employee who submitted the leave request
- The employee is waiting for approvals from their supervisors/managers
- Use "your leave request" when referring to the request
- Use "awaiting approval" or "pending approval" when describing current status

Conversation history:
{conversation_history}

Employee's current question: {user_question}

Your leave request information:
- Employee: {extracted_data.get('full-name', 'N/A')} ({extracted_data.get('employee-code-designation', 'N/A')})
- Request Type: {extracted_data.get('type', 'N/A')}
- Overall Status: {extracted_data.get('overall-status', 'N/A')}
- Leave Type: {extracted_data.get('leave-type', 'N/A')}
- Pay Type: {extracted_data.get('pay-type', 'N/A')}
- Leave Period: {extracted_data.get('leave-period', 'N/A')}
- Total Duration: {extracted_data.get('total-duration', 'N/A')}
- Resumption Date: {extracted_data.get('resumption-date', 'N/A')}
- Application Submitted: {extracted_data.get('application-submitted', 'N/A')}
- Reason: {extracted_data.get('reason', 'N/A')}
- Documents: {extracted_data.get('documents', 'No documents attached')}

Approval process status:
- Total approval stages: {total_stages}
- Currently pending at stage: {current_approval_stage}{is_final_str}
- Awaiting approval from: {current_step['name']} ({current_step['designation']})
- Current status: {current_step['status']}

All approvers in your approval chain:
{all_approvers_str}

Completed approvals:
{previous_approvers_str}

Remaining approvers (after current stage):
{future_approvers_str}

Please provide a natural, user-friendly response that directly answers the employee's question about their leave request status. Focus on what they need to know about their request's progress and next steps.
"""
            response = llm.invoke([HumanMessage(content=prompt)]).content.strip()
            return {
                "messages": state["messages"] + [AIMessage(content=response)],
                "task_id": task_id,
                "company_id": company_id,
                "language": language,
                "action": None,
                "user_id": state.get("user_id"),
                "token": state.get("token")
            }
        else:
            error_msg = t["no_current_step"]
            return {
                "messages": state["messages"] + [AIMessage(content=error_msg)],
                "task_id": task_id,
                "company_id": company_id,
                "language": language,
                "action": None,
                "user_id": state.get("user_id"),
                "token": state.get("token")
            }
        
    except requests.RequestException as e:
        logger.error(f"API request failed: {e}")
        error_msg = t["api_fetch_error"].format(error=str(e))
        widget = {
            "type": "card",
            "status": "error",
            "title": "Unable to fetch leave request details",
            "message": "👉 Please try again later."
        }
        return {
            "messages": state["messages"] + [AIMessage(content=error_msg)],
            "task_id": task_id,
            "company_id": company_id,
            "language": language,
            "action": None,
            "user_id": state.get("user_id"),
            "token": state.get("token"),
            "widget": widget
        }
    except Exception as e:
        logger.error(f"Error processing leave request: {e}")
        error_msg = t["retrieval_error"]
        widget = {
            "type": "card",
            "status": "error",
            "title": "Error processing your request",
            "message": "👉 Please try again later."
        }
        return {
            "messages": state["messages"] + [AIMessage(content=error_msg)],
            "task_id": task_id,
            "company_id": company_id,
            "language": language,
            "action": None,
            "user_id": state.get("user_id"),
            "token": state.get("token"),
            "widget": widget
        }
        
def classify_input(step, user_input, state):
    """Classify user input as expected format or question."""
    language = state.get("language", "en")
    prompt = f"""
    You are assisting with a leave application. The current step is: {step}.
    The user said: "{user_input}"
    The language is: {language}
    Based on the step, determine if the user is providing the expected input or asking a question.

    Expected inputs by step:
    - collect_combined_input:
        • CSV: 'leaveTypeNumber,DD MM YYYY,DD MM YYYY' (e.g., '1,01 01 2023,05 01 2023')
        • OR JSON object with at least: startDate, endDate, and one of leaveTypeNumber | leaveTypeId | employeeLeaveTypeId.
          May also include: annualVacationRuleKSA, uploadFileIfLeaveExceeds, isRejoiningConfirmationRequired.

    - collect_reason_and_document:
        • CSV: 'DD MM YYYY,reason,uploadSegment' (e.g., '06 01 2023,Medical leave,doc123,pdf,doc.pdf' or 'none,Medical leave,none')
        • OR JSON object:
          {{
            "resumptionDate": "DD MM YYYY" | "none",
            "reason": "text",
            "documents": [{{"documentId":"...","documentType":"...","thumbnailId":"..."}}]  # optional
          }}

    - collect_annual_leave_details:
        JSON object from form (e.g., '{{"annualVacationDetailsKSA": {{...}}, "ticketRequest": {{...}} }}')

    - confirm_application:
        'yes' or 'no' (or 'نعم'/'لا' for Arabic)

    Reply with EXACTLY one word: expected  OR  question
    """
    resp = llm.invoke([HumanMessage(content=prompt)]).content.strip().lower()
    logger.info(f"Classification for step '{step}', input '{user_input}': {resp}")
    return "expected" if resp.startswith("expected") else "question"


def handle_question(step, question, state):
    """Handle user questions about leave policies."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }

    try:
        LEAVE_API_TOKEN = state["token"] if state["token"].lower().startswith("bearer ") else f"Bearer {state['token']}"
        types = fetch_leave_types(
        state["company_id"],
        state["employee_id"],
        LEAVE_API_TOKEN
        )
        mapped_leaves = map_leave_types(types, language)
        leave_data_str = (
            (t["available_leave_types"] + ":\n\n") +
            "\n\n".join([
                f"{leave['leave_type_name']}:\n"
                f"- {t['pay_type']}: {leave['pay_type']}\n"
                f"- {t['active']}: {leave['isActive']}"
                for leave in mapped_leaves if leave["isActive"]
            ])
        )
    except Exception as e:
        logger.error(f"Error fetching leave data: {e}")
        leave_data_str = t["unable_to_fetch"]

    context = f"""
You are assisting with a leave application process. The current step is: {step}.
Language: {language}
**User's Question:**
"{question}"
**Leave Data (if needed):**
{leave_data_str}
**Instructions:**
- Answer the question concisely in the specified language.
- Use the leave data if relevant (e.g., for leave type questions like 'What is sick leave?').
- For leave balance queries, respond with: "{t['balance_unavailable']}"
- For document upload queries, use the leave data to specify requirements.
- For unrelated questions (e.g., employee ID, payroll), respond with: "{t['complete_leave_first']}"
- If the answer requires specific data (e.g., leave type details), append '[DATA: key, param]' to the response, where 'key' is 'leave_types' or 'balance', and 'param' is optional (e.g., '[DATA: balance, sick leave]').
- Provide the answer as plain text, without any JSON formatting or code blocks.
"""

    response = llm.invoke([HumanMessage(content=context)]).content.strip()
    logger.info(f"LLM response: {response}")

    data_needed = []
    if "[DATA:" in response:
        start = response.index("[DATA:")
        end = response.index("]", start)
        data_part = response[start + 6:end].strip()
        response = response[:start].strip()
        data_needed = data_part.split(",")
        data_needed = [d.strip() for d in data_needed]

    data = {
        "answer": response or t["error_processing_question"],
        "data_needed": data_needed
    }

    answer = data["answer"]
    if data_needed:
        key = data_needed[0]
        param = data_needed[1] if len(data_needed) > 1 else None
        try:
            data_value = fetch_data(key, state, param)
            answer = answer.replace("{{data}}", data_value)
        except Exception as e:
            logger.error(f"Error fetching dynamic data: {e}")
            answer = t["error_processing_question"]

    return answer


def out_of_scope_agent(state: State) -> State:
    """Handle out-of-scope queries."""
    logger.info("Out-of-scope agent triggered")
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    out_of_scope_msg = t["out_of_scope"]
    return {
        "messages": state["messages"] + [AIMessage(content=out_of_scope_msg)],
        "task_id": state.get("task_id"),
        "company_id": state.get("company_id"),
        "language": language,
        "action": None,
        "user_id": state.get("user_id"),
        "token": state.get("token")
    }

def cancel_decision_making(state: State) -> State:
    """Handle the cancellation decision-making process."""
    step = state.get("current_step", "start")
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    logger.info(f"Cancel decision making step: {step}")

    if step == "start":
        question = t["cancel_confirmation"]
        widget = {
            "confirmation": {
                "type": "confirmation",
                "title": t["confirm_cancellation_title"],
                "message": question,
                "options": [
                    {"label": t["yes"], "value": "yes"},
                    {"label": t["no"], "value": "no"}
                ]
            },
            "reason_input": {
                "type": "reason_input",
                "title": t["reason_input_title"],
                "placeholder": t["reason_input_placeholder"],
                "required": True
            }
        }
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=question)],
            "current_step": "collect_response",
            "widget": widget
        }

    elif step == "collect_response":
        user_response = state["messages"][-1].content.strip()
        lr = user_response.lower()

        if lr in ["yes", "no", "نعم", "لا"]:
            confirmation = lr
            reason = ""
        else:
            parts = user_response.split(",", 1)
            if len(parts) == 2:
                first, second = parts[0].strip(), parts[1].strip()
                f_l, s_l = first.lower(), second.lower()
                if f_l in ["yes", "no", "نعم", "لا"] and s_l not in ["yes", "no", "نعم", "لا"]:
                    confirmation, reason = f_l, second
                else:
                    reason, confirmation = first, s_l
            else:
                reask_msg = t["respond_yes_no"]
                return {
                    **state,
                    "messages": state["messages"] + [AIMessage(content=reask_msg)],
                    "current_step": "collect_response",
                    "widget": state.get("widget")
                }

        if confirmation in ["yes", "نعم"]:
            return handle_workflow_action(state, 8, "cancel", reason)
        else:
            cancel_msg = t["cancellation_aborted"]
            widget = {
                "type": "card",
                "status": "error",
                "title": t["cancelled_title"],
                "message": t["cancelled_message"]
            }
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=cancel_msg)],
                "current_step": None,
                "decision_type": None,
                "widget": None,
                "reason": None,
                "action": None
            }

    reask_msg = t["respond_yes_no"]
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=reask_msg)],
        "current_step": "collect_response",
        "widget": None        
    }
    
def withdraw_decision_making(state: State) -> State:
    """Handle the withdrawal decision-making process."""
    step = state.get("current_step", "start")
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    logger.info(f"Withdraw decision making step: {step}")

    if step == "start":
        question = "Withdrawal confirmation"
        widget = {
            "confirmation": {
                "type": "confirmation",
                "title": "Confirm withdrawal",
                "message": question,
                "options": [
                    {"label": t["yes"], "value": "yes"},
                    {"label": t["no"], "value": "no"}
                ]
            },
            "reason_input": {
                "type": "reason_input",
                "title": t["reason_input_title"],
                "placeholder": t["reason_input_placeholder"],
                "required": False
            }
        }
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=question)],
            "current_step": "collect_response",
            "widget": widget
        }

    elif step == "collect_response":
        user_response = state["messages"][-1].content.strip()
        lr = user_response.lower()

        if lr in ["yes", "no", "نعم", "لا"]:
            confirmation = lr
            reason = ""
        else:
            parts = user_response.split(",", 1)
            if len(parts) == 2:
                first, second = parts[0].strip(), parts[1].strip()
                f_l, s_l = first.lower(), second.lower()
                if f_l in ["yes", "no", "نعم", "لا"] and s_l not in ["yes", "no", "نعم", "لا"]:
                    confirmation, reason = f_l, second
                else:
                    reason, confirmation = first, s_l
            else:
                reask_msg = t["respond_yes_no"]
                return {
                    **state,
                    "messages": state["messages"] + [AIMessage(content=reask_msg)],
                    "current_step": "collect_response",
                    "widget": state.get("widget")
                }

        if confirmation in ["yes", "نعم"]:
            return handle_workflow_action(state, 9, "withdraw", reason)
        else:
            cancel_msg = "Withdrawal aborted"
            widget = {
                "type": "card",
                "status": "error",
                "title": "Withdrawn",
                "message": "Withdrawal request aborted"
            }
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=cancel_msg)],
                "current_step": None,
                "decision_type": None,
                "widget":      None,
                "reason": None,
                "action": None
            }

    reask_msg = t["respond_yes_no"]
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=reask_msg)],
        "current_step": "collect_response",
        "widget": None 
    }

    
def reinitiate_decision_making(state: State) -> State:
    msgs = state["messages"]
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    raw = state["token"]
    LEAVE_API_TOKEN = raw if raw.lower().startswith("bearer ") else f"Bearer {raw}"

    # helper: build restart widget + move to error_restart
    def make_restart(err_msg: str):
        restart_widget = {
            "restart": {
                "type": "confirmation",
                "title": t.get("apply_leave_again_title", "Try again?"),
                "message": err_msg or t.get("error_fetching_leave_types", "Error fetching leave types. Please try later."),
                "options": [
                    {"label": t.get("yes", "Yes"), "value": "Apply for leave"},
                    {"label": t.get("no", "No"),   "value": "No"},
                ]
            }
        }
        return {
            **state,
            "messages": msgs + [AIMessage(content=t.get("apply_leave_again_prompt", "Would you like to try applying again?"))],
            "widget": restart_widget,
            "current_step": "error_restart",
            "is_error": False
        }

    # ——— Handle the “Apply for leave?” after an overlap/any restart error ———
    if state.get("current_step") == "error_restart":
        answer = msgs[-1].content.strip().lower()
        if answer in ["yes", "apply for leave"]:
            try:
                # 1) fetch leave types
                types = fetch_leave_types(state["company_id"], state["employee_id"], LEAVE_API_TOKEN)
                active = []
                for lt in types:
                    if not lt.get("isActive"):
                        continue
                    grants = lt.get("employeeLeaveGrantEntitlements", [])
                    limit = (
                        grants[0]["grantFrequencyLimit"]["limit"]
                        if grants and grants[0].get("isLimitedOnFrequency")
                        else "∞"
                    )
                    active.append({
                        "idx": len(active) + 1,
                        "name": lt["leaveTypeName"][language]["name"],
                        "leaveTypeName": lt["leaveTypeName"],
                        "leaveTypeId": lt["leaveTypeId"],
                        "employeeLeaveTypeId": lt["id"],
                        "grantLimit": limit
                    })
                if not active:
                    return {
                        **state,
                        "messages": msgs + [AIMessage(content=t["no_active_leave_types"])],
                        "current_step": "complete",
                        "is_error": True
                    }

                # 2) build the START widget (same as start)
                widget = {
                    "type": "reinitiate_leave_step1",
                    "dropdown": {
                        "type": "dropdown",
                        "title": t["select_leave_type"],
                        "options": [{"label": lt["name"], "value": str(lt["idx"])} for lt in active]
                    },
                    "calendar": {
                        "type": "calendar",
                        "title": t["select_date_range"],
                        "selectionMode": "range",
                        "readOnlyInput": True,
                        "hideOnRangeSelection": True
                    }
                }

                return {
                    **state,
                    "current_step": "collect_combined_input",
                    "available_leave_types": active,
                    "widget": widget,
                    "messages": msgs + [AIMessage(content=t["select_leave_prompt"])],
                    "is_error": False
                }

            except Exception as e:
                logger.error(f"Error re-starting leave flow after overlap: {e}", exc_info=True)
                # keep user in restart loop instead of hard failing
                return make_restart(t.get("error_fetching_leave_types", "Error fetching leave types. Please try later."))
        else:
            # user said "no" → end the flow
            return {**state, "current_step": "complete"}

    # Determine current step (default to "start")
    step = state.get("current_step", "start")
    print(step)

    ### STEP: START
    if step == "start":
        try:
            # Fetch task data to get approver details
            raw_token = state["token"]
            token = raw_token if raw_token.lower().startswith("bearer ") else f"Bearer {raw_token}"
            task_data = fetch_task_data(state["task_id"], state["company_id"], language, token)
            state["applicationFormId"] = task_data["applicationFormId"]

            # Extract approver name and comment
            approver_data = task_data.get("pendingAt", {}).get("assignedBy", {}).get("employee", {})
            approver_name = approver_data.get("name", {}).get(language, {}).get("fullName", "") or \
                            approver_data.get("name", {}).get("en", {}).get("fullName", "Unknown")
            approver_comment = task_data.get("pendingAt", {}).get("sendBackComments", "No comments provided")

            types = fetch_leave_types(state["company_id"], state["employee_id"], LEAVE_API_TOKEN)
            active = []
            for lt in types:
                if not lt.get("isActive"):
                    continue
                grants = lt.get("employeeLeaveGrantEntitlements", [])
                limit = (
                    grants[0]["grantFrequencyLimit"]["limit"]
                    if grants and grants[0].get("isLimitedOnFrequency")
                    else "∞"
                )
                active.append({
                    "idx": len(active) + 1,
                    "name": lt["leaveTypeName"][language]["name"],
                    "leaveTypeName": lt["leaveTypeName"],
                    "leaveTypeId": lt["leaveTypeId"],
                    "employeeLeaveTypeId": lt["id"],
                    "grantLimit": limit
                })
            if not active:
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t["no_active_leave_types"])],
                    "current_step": "complete",
                    "is_error": True
                }

            widget = {
                "type": "reinitiate_leave_step1",
                "approver_name": approver_name,
                "approver_comment": approver_comment,
                "dropdown": {
                    "type": "dropdown",
                    "title": t["select_leave_type"],
                    "options": [{"label": lt["name"], "value": str(lt["idx"])} for lt in active]
                },
                "calendar": {
                    "type": "calendar",
                    "title": t["select_date_range"],
                    "selectionMode": "range",
                    "readOnlyInput": True,
                    "hideOnRangeSelection": True
                }
            }
            return {
                **state,
                "messages": msgs + [AIMessage(content=t["select_leave_prompt"])],
                "widget": widget,
                "current_step": "collect_combined_input",
                "available_leave_types": active,
                "is_error": False
            }
        except Exception as e:
            logger.error(f"Error in start step: {e}")
            return make_restart(t.get("error_fetching_leave_types", "Error fetching leave types. Please try later."))

    # original & lower-cased user input
    raw_input  = msgs[-1].content.strip()
    user_input = raw_input.lower()

    if user_input == "cancel":
        widget = {"type": "card", "title": t["canceled_title"], "details": {"Message": t["canceled_message"]}}
        return {**state, "messages": msgs + [AIMessage(content=t["leave_canceled"])], "widget": widget, "current_step": "complete", "is_error": False}

    ### STEP: COLLECT COMBINED INPUT (LEAVE TYPE + DATE RANGE)
    if step == "collect_combined_input":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            active = state.get("available_leave_types", [])
            try:
                selected = None
                start_s = None
                end_s = None

                json_payload = None
                try:
                    json_payload = json.loads(raw_input)
                except Exception:
                    json_payload = None

                if isinstance(json_payload, dict):
                    leave_type_number = json_payload.get("leaveTypeNumber")
                    start_s = (json_payload.get("startDate") or "").strip()
                    end_s   = (json_payload.get("endDate")   or "").strip()
                    if not start_s or not end_s:
                        raise ValueError("invalid_format")

                    if leave_type_number is not None:
                        try:
                            choice = int(str(leave_type_number))
                            selected = next(lt for lt in active if lt["idx"] == choice)
                        except Exception:
                            selected = None

                    if selected is None:
                        emp_lt_id = json_payload.get("employeeLeaveTypeId")
                        lt_id     = json_payload.get("leaveTypeId")
                        if emp_lt_id:
                            selected = next((lt for lt in active if lt["employeeLeaveTypeId"] == emp_lt_id), None)
                        if selected is None and lt_id:
                            selected = next((lt for lt in active if lt["leaveTypeId"] == lt_id), None)

                    if selected is None:
                        raise ValueError("invalid_leave_type")

                    # client hints for downstream
                    state["client_annualVacationRuleKSA"]            = json_payload.get("annualVacationRuleKSA")
                    state["client_uploadFileIfLeaveExceeds"]         = json_payload.get("uploadFileIfLeaveExceeds")
                    state["client_isRejoiningConfirmationRequired"]  = json_payload.get("isRejoiningConfirmationRequired")

                else:
                    parts = user_input.split(",")
                    if len(parts) != 3:
                        raise ValueError("invalid_format")
                    leave_type_input, start_s, end_s = parts
                    try:
                        choice = int(leave_type_input)
                        selected = next(lt for lt in active if lt["idx"] == choice)
                    except Exception:
                        raise ValueError("invalid_leave_type")

                # parse dates
                start_dt = datetime.strptime(start_s.strip(), "%d %m %Y")
                end_dt   = datetime.strptime(end_s.strip(),   "%d %m %Y")
                if end_dt < start_dt:
                    raise ValueError("end_date_before_start")

                default_rj_dt = end_dt + timedelta(days=1)
                default_resumption_date = default_rj_dt.strftime("%d %m %Y")

                start_iso = start_dt.strftime("%Y-%m-%dT00:00:00.00")
                end_iso   = end_dt.strftime("%Y-%m-%dT00:00:00.00")

                # API calls
                cal = fetch_calendar(
                    state["company_id"],
                    state["employee_id"],
                    selected["employeeLeaveTypeId"],
                    start_iso,
                    end_iso,
                    LEAVE_API_TOKEN
                )
                res = fetch_restriction(
                    state["company_id"],
                    state["employee_id"],
                    selected["leaveTypeId"],
                    start_iso,
                    end_iso,
                    LEAVE_API_TOKEN
                )

                applied_days = sum(1 for e in cal if e.get("isConsideredLeave"))
                _ = format_calendar(cal, t)

                # server restrictions with client fallbacks
                restrictions = (res or {}).get("employeeLeaveRestrictions", {}) or {}

                # isRejoiningConfirmationRequired (server-first, fallback to client hint)
                is_rejoin_required = restrictions.get("isRejoiningConfirmationRequired")
                if is_rejoin_required is None:
                    is_rejoin_required = bool(state.get("client_isRejoiningConfirmationRequired", False))
                is_rejoin_required = bool(is_rejoin_required)

                # uploadFileIfLeaveExceeds (server-first, fallback to client hint)
                upload_rule = restrictions.get("uploadFileIfLeaveExceeds")
                if upload_rule is None:
                    client_upload = state.get("client_uploadFileIfLeaveExceeds")
                    if isinstance(client_upload, dict):
                        upload_rule = {
                            "isAllowed": bool(client_upload.get("isAllowed", False)),
                            "limit": client_upload.get("limit", 0)
                        }
                    else:
                        upload_rule = {"isAllowed": False, "limit": 0}

                # *** PROPER VALIDATION: require upload only if allowed AND applied_days > limit ***
                limit = int(upload_rule.get("limit", 0) or 0)
                requires_upload = bool(upload_rule.get("isAllowed", False)) and int(applied_days) > limit

                state_update = {
                    "selected_leave_type": selected,
                    "start_date": start_iso,
                    "end_date": end_iso,
                    "calendar_data": cal,
                    "restriction_data": res,
                    "applied_days": applied_days,
                    "is_rejoin_required": is_rejoin_required,
                    "requires_upload": requires_upload,
                    "upload_limit": limit
                }

                widget = {
                    "type": "reinitiate_leave_step2",
                    "title": t["upload_document"],
                    "accept": [".pdf", ".jpg", ".png"],
                    "isRejoiningConfirmationRequired": is_rejoin_required,
                    "uploadFileIfLeaveExceeds": requires_upload,
                    "uploadLimit": limit,
                    "appliedDays": applied_days,
                    "defaultResumptionDate": default_resumption_date,
                    "selected_leave_type": selected,
                }

                return {
                    **state,
                    **state_update,
                    "messages": msgs + [AIMessage(content=t["reason_document_prompt"])],
                    "widget": widget,
                    "current_step": "collect_reason_and_document",
                    "is_error": False
                }

            except ValueError as e:
                error_key = e.args[0]
                error_msg = t.get(error_key, str(e))
                return {**state, "messages": msgs + [AIMessage(content=error_msg)], "is_error": False}
            except Exception as e:
                logger.error(f"Error in collect_combined_input: {e}", exc_info=True)
                return {**state, "messages": msgs + [AIMessage(content=t["error_processing_selection"])], "is_error": False}
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {**state, "messages": msgs + [AIMessage(content=f"{answer} {t['select_leave_prompt']}")], "is_error": False}

    ### STEP: COLLECT REASON AND DOCUMENT
    if step == "collect_reason_and_document":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
            
                resump_in = None
                reason = None
                documents = None

                json_payload = None
                try:
                    json_payload = json.loads(raw_input)
                except Exception:
                    json_payload = None

                if isinstance(json_payload, dict):
                    resump_in = (json_payload.get("resumptionDate") or "").strip() or "none"
                    reason = (json_payload.get("reason") or "").strip()
                    docs_in = json_payload.get("documents")
                    if isinstance(docs_in, list):
                        documents = []
                        for d in docs_in:
                            if not isinstance(d, dict):
                                continue
                            doc_id = (d.get("documentId") or "").strip()
                            doc_type = (d.get("documentType") or "").strip()
                            thumbnail_id = (d.get("thumbnailId") or "").strip()
                            if doc_id and doc_type and thumbnail_id:
                                documents.append({
                                    "documentId": doc_id,
                                    "documentType": doc_type,
                                    "thumbnailId": thumbnail_id
                                })
                    else:
                        documents = []
                else:
                    # CSV path: split FIRST TWO UNESCAPED commas => resumption, reason, upload
                    parts = re.split(r'(?<!\\),', raw_input, maxsplit=2)
                    if len(parts) < 3:
                        raise ValueError("invalid_reason_format")
                    resump_in = parts[0].strip()
                    # unescape '\,' in reason
                    reason = parts[1].strip().replace("\\,", ",")
                    upload_part = parts[2].strip()

                    # Parse upload segment(s)
                    if upload_part.lower() == "none":
                        documents = []
                    elif "|" in upload_part or ";" in upload_part:
                        # Multi-doc: id|type|thumb;id2|type2|thumb2
                        documents = []
                        for seg in [s for s in upload_part.split(";") if s.strip()]:
                            triplet = [p.strip() for p in seg.split("|")]
                            if len(triplet) != 3 or not all(triplet):
                                raise ValueError("invalid_upload_segment")
                            doc_id, doc_type, thumbnail_id = triplet
                            documents.append({
                                "documentId": doc_id,
                                "documentType": doc_type,
                                "thumbnailId": thumbnail_id
                            })
                    else:
                        # Legacy single: id,type,thumb
                        parts3 = [p.strip() for p in upload_part.split(",")]
                        if len(parts3) != 3 or not all(parts3):
                            raise ValueError("invalid_upload_segment")
                        doc_id, doc_type, thumbnail_id = parts3
                        documents = [{
                            "documentId": doc_id,
                            "documentType": doc_type,
                            "thumbnailId": thumbnail_id
                        }]

                # ---- validations & state updates ----
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("reason_required")

                state["reason"] = reason.strip()

                # Resumption date
                if resump_in.lower() == "none":
                    if bool(state.get("is_rejoin_required", False)):
                        raise ValueError("resumption_required")
                    end_dt = datetime.fromisoformat(state["end_date"])
                    rj_dt = end_dt + timedelta(days=1)
                else:
                    try:
                        rj_dt = datetime.strptime(resump_in, "%d %m %Y")
                    except ValueError:
                        raise ValueError("invalid_resumption_date")
                state["rejoining_date_iso"] = rj_dt.strftime("%Y-%m-%dT00:00:00.00")

                # Document requirement
                if not isinstance(documents, list):
                    documents = []
                if not documents and bool(state.get("requires_upload", False)):
                    raise ValueError("document_required")
                state["documents"] = documents

                # Build preview / next step
                sd = datetime.fromisoformat(state["start_date"])
                ed = datetime.fromisoformat(state["end_date"])
                ad = datetime.now()

                def fmt(d): return d.strftime("%d %m %Y")

                if state["selected_leave_type"]["leaveTypeName"]["en"]["name"].lower() == "annual leave":
                    restrictions_obj = (state.get("restriction_data") or {}).get("employeeLeaveRestrictions") or {}
                    rule_from_server = restrictions_obj.get("annualVacationRuleKSA")
                    rule_ksa = rule_from_server if rule_from_server is not None else state.get("client_annualVacationRuleKSA")

                    widget = {
                        "type": "reinitiate_leave_step3",
                        "title": t["annual_leave_details_title"],
                        "fields": [
                            {
                                "type": "checkbox",
                                "label": t["request_advanced_pay"],
                                "name": "request_advanced_pay",
                                "required": state["applied_days"] >= 5,
                                "value": f"{fmt(sd)} - {fmt(ed)}",
                                "note": t["advanced_pay_note"] if state["applied_days"] >= 5 else None
                            },
                            {"type": "date", "label": t["advanced_pay_start"], "name": "advanced_pay_start", "conditional": "request_advanced_pay"},
                            {"type": "date", "label": t["advanced_pay_end"],   "name": "advanced_pay_end",   "conditional": "request_advanced_pay"},
                            {"type": "checkbox", "label": t["request_air_ticket"], "name": "request_air_ticket", "required": False},
                            {
                                "type": "dropdown",
                                "label": t["trip_type"],
                                "name": "trip_type",
                                "options": [{"label": t["one_way"], "value": "1"}, {"label": t["round_trip"], "value": "2"}],
                                "conditional": "request_air_ticket"
                            },
                            {"type": "date", "label": t["departure_date"], "name": "departure_date", "conditional": "request_air_ticket"},
                            {"type": "date", "label": t["return_date"],    "name": "return_date",    "conditional": "request_air_ticket and trip_type == '2'"},
                            {"type": "checkbox", "label": t["request_visa"], "name": "request_visa", "required": False},
                            {"type": "date", "label": t["visa_start"], "name": "visa_start", "conditional": "request_visa"},
                            {"type": "date", "label": t["visa_end"],   "name": "visa_end",   "conditional": "request_visa"},
                        ],
                        "annualVacationRuleKSA": rule_ksa
                    }
                    return {
                        **state,
                        "messages": msgs + [AIMessage(content=t["annual_leave_details_prompt"])],
                        "widget": widget,
                        "current_step": "collect_annual_leave_details",
                        "is_error": False
                    }
                else:
                    details = {
                        t["leave_type"]: state["selected_leave_type"]["name"],
                        t["leave_period"]: f"{fmt(sd)} - {fmt(ed)}",
                        t["applied_on"]: fmt(ad),
                        t["rejoin_on"]: fmt(rj_dt),
                        t["reason"]: state["reason"]
                    }
                    if state.get("documents"):
                        details[t["document"]] = ", ".join(d["thumbnailId"] for d in state["documents"])

                    widget = {
                        "type": "reinitiate_leave_step4",
                        "card": {"type": "card", "title": t["leave_details"], "details": details},
                        "confirmation": {
                            "type": "confirmation",
                            "title": t["confirm_application"],
                            "options": [{"label": t["yes"], "value": "yes"}, {"label": t["no"], "value": "no"}]
                        }
                    }
                    return {
                        **state,
                        "messages": msgs + [AIMessage(content=t["confirm_prompt"])],
                        "widget": widget,
                        "current_step": "confirm_application",
                        "is_error": False
                    }

            except ValueError as e:
                key = e.args[0]
                if key == "invalid_upload_segment":
                    msg = "Invalid upload segment. Send 'none', a single 'docId,ext,filename', or multiple 'docId|ext|filename;docId2|ext2|filename2'."
                else:
                    msg = t.get(key, "Please check your inputs and try again.")
                return {**state, "messages": msgs + [AIMessage(content=msg)], "is_error": False}
            except Exception as e:
                logger.error(f"Error in collect_reason_and_document: {e}", exc_info=True)
                return {**state, "messages": msgs + [AIMessage(content=t['fallback_error'])], "is_error": True}
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {**state, "messages": msgs + [AIMessage(content=f"{answer} {t['reason_document_prompt']}")], "is_error": False}

    ### STEP: COLLECT ANNUAL LEAVE DETAILS
    if step == "collect_annual_leave_details":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
                form_data = json.loads(raw_input)
                state["annual_leave_details"] = form_data

                annual_details = form_data.get("annualVacationDetailsKSA", {})
                is_adv_pay = annual_details.get("isAdvancePayRequested", False)
                is_ticket  = annual_details.get("isAirTicketRequested", False)
                is_visa    = annual_details.get("isVisaRequested", False)

                advance_pay    = form_data.get("advancePay", {}) if is_adv_pay else {}
                ticket_request = form_data.get("ticketRequest", {}) if is_ticket else {}
                visa_request   = form_data.get("visaRequest", {}) if is_visa else {}

                sd = datetime.fromisoformat(state["start_date"])
                ed = datetime.fromisoformat(state["end_date"])
                ad = datetime.now()
                rj = datetime.fromisoformat(state["rejoining_date_iso"])

                def fmt(d): return d.strftime("%d %m %Y")
                def fmt_detailed(d_str):
                    if not d_str: return ""
                    dt_obj = datetime.fromisoformat(d_str.split('T')[0])
                    return dt_obj.strftime("%a, %d %b, %Y")

                main_details = {
                    t["leave_type"]: state["selected_leave_type"]["name"],
                    t["leave_period"]: f"{fmt(sd)} - {fmt(ed)}",
                    t["applied_on"]: fmt(ad),
                    t["rejoin_on"]: fmt(rj),
                    t["reason"]: state["reason"],
                }
                if state.get("documents"):
                    main_details[t["document"]] = state["documents"][0]["thumbnailId"]

                if is_adv_pay:
                    main_details[t.get("advanced_pay", "Advanced Pay")] = t.get("requested", "Requested")
                if is_ticket:
                    trip_type_code = ticket_request.get("employeeTicket", {}).get("tripType", "1")
                    main_details[t.get("air_ticket", "Air Ticket")] = t.get("round_trip", "Round Trip") if trip_type_code == "2" else t.get("one_way", "One Way")
                if is_visa:
                    is_multi = visa_request.get("employeeVisaDetails", {}).get("isMultiExitReEntry")
                    visa_type = t.get("Multi Exit Re-Entry", "Multi Exit Re-Entry") if is_multi else t.get("Single Entry", "Single Entry")
                    main_details[t.get("visa", "Visa")] = visa_type

                card = {"type": "card", "title": t["leave_details"], "details": main_details}

                if is_adv_pay and advance_pay:
                    card[t.get("advanced_pay", "Advanced Pay")] = {
                        t.get("advanced_pay_start", "Advanced Pay Start Date"): fmt_detailed(advance_pay.get("startDate")),
                        t.get("advanced_pay_end", "Advanced Pay End Date"):   fmt_detailed(advance_pay.get("endDate")),
                    }

                if is_ticket and ticket_request:
                    emp_ticket = ticket_request.get("employeeTicket", {})
                    trip_type_code = emp_ticket.get("tripType", "1")
                    trip_type_label = t.get("round_trip", "Round Trip") if trip_type_code == "2" else t.get("one_way", "One Way")
                    air_ticket_details = { t.get("trip_type", "Trip Type"): trip_type_label }

                    trip_details = emp_ticket.get("roundTrip", {}) if trip_type_code == "2" else emp_ticket.get("oneWayTrip", {})
                    if trip_details:
                        air_ticket_details[t.get("departure_date", "Departure Date")] = fmt_detailed(trip_details.get("departureDate"))
                        if trip_type_code == "2":
                            air_ticket_details[t.get("return_date", "Return Date")] = fmt_detailed(trip_details.get("returnDate"))
                        air_ticket_details[t.get("departure_station", "Departure Station")] = trip_details.get("origin", "")
                        air_ticket_details[t.get("arrival_station", "Arrival Station")]     = trip_details.get("destination", "")

                    dependents = ticket_request.get("dependentInformations", [])
                    if dependents:
                        air_ticket_details[t.get("dependents", "Dependents")] = f"{len(dependents)} dependent(s) included"

                    card[t.get("air_ticket", "Air Ticket")] = air_ticket_details

                if is_visa and visa_request:
                    emp_visa = visa_request.get("employeeVisaDetails", {})
                    visa_dates = emp_visa.get("visaDates", {})
                    is_multi   = emp_visa.get("isMultiExitReEntry", False)
                    visa_type_label = t.get("Multi Exit Re-Entry", "Multi Exit Re-Entry") if is_multi else t.get("Single Entry", "Single Entry")
                    visa_details = {
                        t.get("visa_type", "Visa Type"): visa_type_label,
                        t.get("exit_date", "Exit Date"):   fmt_detailed(visa_dates.get("startDate")),
                        t.get("entry_date", "Entry Date"): fmt_detailed(visa_dates.get("endDate")),
                    }
                    dependents = visa_request.get("dependentInformations", [])
                    if dependents:
                        visa_details[t.get("dependents", "Dependents")] = f"{len(dependents)} dependent(s) included"
                    card[t.get("visa", "Visa")] = visa_details

                widget = {
                    "type": "reinitiate_leave_step4",
                    "card": card,
                    "confirmation": {
                        "type": "confirmation",
                        "title": t["confirm_application"],
                        "options": [{"label": t["yes"], "value": "yes"}, {"label": t["no"], "value": "no"}]
                    }
                }
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t["confirm_prompt"])],
                    "widget": widget,
                    "current_step": "confirm_application",
                    "is_error": False
                }
            except Exception as e:
                logger.error(f"Error in collect_annual_leave_details: {e}", exc_info=True)
                return {**state, "messages": msgs + [AIMessage(content=t["error_processing_annual_details"])], "is_error": False}
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {**state, "messages": msgs + [AIMessage(content=f"{answer} {t['annual_leave_details_prompt']}")], "is_error": False}

    ### STEP: CONFIRM APPLICATION
    if step == "confirm_application":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            yes_responses = ["yes", "نعم"]
            no_responses = ["no", "لا"]
            if any(word in user_input.lower() for word in yes_responses):
                try:
                    sd = datetime.fromisoformat(state["start_date"])
                    ed = datetime.fromisoformat(state["end_date"])
                    ad = datetime.now()
                    rj = datetime.fromisoformat(state["rejoining_date_iso"])
                    base_payload = {
                        "reason": state["reason"],
                        "leavePeriod": {"startDate": state["start_date"], "endDate": state["end_date"]},
                        "leaveDetails": {
                            "unitOfLeave": 1,
                            "dayLeaveDetails": [{
                                "date": (sd + timedelta(days=i)).strftime("%Y-%m-%dT00:00:00"),
                                "dayType": 1,
                                "daySessionDetails": {"daySessionType": 2},
                                "isConsideredLeave": True
                            } for i in range((ed - sd).days + 1)]
                        },
                        "documents": state.get("documents", []),
                        "applicationDate": ad.strftime("%Y-%m-%dT00:00:00.00"),
                        "rejoiningDate": state["rejoining_date_iso"]
                    }

                    if state["selected_leave_type"]["leaveTypeName"]["en"]["name"].lower() == "annual leave":
                        annual_details_from_state = state["annual_leave_details"]
                        ksa_details = annual_details_from_state.get("annualVacationDetailsKSA", {})
                        original_ticket_request = annual_details_from_state.get("ticketRequest")
                        corrected_ticket_request = None
                        if original_ticket_request and ksa_details.get("isAirTicketRequested"):
                            corrected_ticket_request = original_ticket_request.copy()
                            if "employeeTicket" in corrected_ticket_request:
                                emp_ticket = corrected_ticket_request["employeeTicket"]
                                if emp_ticket.get("oneWayTrip"):
                                    one_way = emp_ticket["oneWayTrip"]
                                    if "origin" in one_way and "destination" in one_way:
                                        one_way["departure"] = one_way.pop("origin")
                                        one_way["arrival"] = one_way.pop("destination")
                            if "dependentInformations" in corrected_ticket_request:
                                for dependent in corrected_ticket_request["dependentInformations"]:
                                    if "ticketDetails" in dependent and dependent["ticketDetails"].get("oneWayTrip"):
                                        one_way = dependent["ticketDetails"]["oneWayTrip"]
                                        if "origin" in one_way and "destination" in one_way:
                                            one_way["departure"] = one_way.pop("origin")
                                            one_way["arrival"] = one_way.pop("destination")

                        payload = {
                            **base_payload,
                            "annualVacationDetailsKSA": {
                                "isAdvancePayRequested": ksa_details.get("isAdvancePayRequested", False),
                                "isAirTicketRequested":   ksa_details.get("isAirTicketRequested", False),
                                "isVisaRequested":        ksa_details.get("isVisaRequested", False)
                            },
                            "advancePay":  annual_details_from_state.get("advancePay") if ksa_details.get("isAdvancePayRequested") else None,
                            "ticketRequest": corrected_ticket_request,
                            "visaRequest":  annual_details_from_state.get("visaRequest")
                        }
                    else:
                        payload = base_payload

                    application_id = state["applicationFormId"]
                    is_annual = (state["selected_leave_type"]["leaveTypeName"]["en"]["name"].lower() == "annual leave")

                    status, result = submit_leave_application(
                        state["company_id"],
                        state["employee_id"],
                        state["selected_leave_type"]["employeeLeaveTypeId"],
                        application_id,
                        payload,
                        LEAVE_API_TOKEN,
                        is_annual=is_annual
                    )

                    if status >= 400:
                        msg = result.get("error", {}).get("message", t["error_submitting"])
                        raise Exception(msg)

                    def fmt(d):
                        d = datetime.fromisoformat(d.rstrip("Z"))
                        return d.strftime("%d %m %Y")

                    approved_on = result.get("approvedOn")
                    approval_status = t["approved"] if approved_on and isinstance(approved_on, str) and not approved_on.startswith("0001") else t["pending"]
                    approved_on_display = fmt(approved_on) if approved_on and isinstance(approved_on, str) and not approved_on.startswith("0001") else t["not_approved"]

                    widget = {
                        "card": {
                            "type": "card",
                            "title": t["submitted_title"],
                            "details": {
                                t["employee_name"]: result["employeeName"][language]["fullName"],
                                t["employee_code"]: result["employeeCode"],
                                t["leave_type"]: result["leaveTypeName"][language]["name"],
                                t["leave_duration"]: f"{result.get('durationApproved', result.get('durationApplied', 0))} {t['days']}",
                                t["leave_period"]: f"{fmt(result['leavePeriod']['startDate'])} - {fmt(result['leavePeriod']['endDate'])}",
                                t["approval_status"]: approval_status,
                                t["applied_on"]: fmt(result["appliedOn"]),
                                t["approved_on"]: approved_on_display
                            }
                        }
                    }
                    return {**state, "messages": msgs + [AIMessage(content=t["await_approval"])], "widget": widget, "current_step": "complete", "is_error": False}
                except Exception as e:
                    restartwidget = {
                        "restart": {
                            "type": "confirmation",
                            "options": [
                                {"label": t["yes"], "value": "Apply for leave"},
                                {"label": t["no"], "value": "No"},
                            ]
                        }
                    }
                    logger.error(f"Error submitting leave: {e}", exc_info=True)
                    return {**state, "messages": msgs + [AIMessage(content=f"{str(e)}")], "widget": restartwidget, "current_step": "error_restart", "is_error": False}
            elif any(word in user_input.lower() for word in no_responses):
                widget = {"type": "card", "title": t["canceled_title"], "details": {"Message": t["canceled_message"]}}
                return {**state, "messages": msgs + [AIMessage(content=t["leave_aborted"])], "current_step": "complete", "widget": widget, "is_error": False}
            else:
                return {**state, "messages": msgs + [AIMessage(content=t["invalid_confirmation"])], "is_error": False}
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {**state, "messages": msgs + [AIMessage(content=f"{answer} {t['confirm_prompt']}")], "is_error": False}

    ### FALLBACK
    return {**state, "messages": msgs + [AIMessage(content=t["fallback_error"])], "current_step": "complete", "is_error": True}


def reinitiate_decision_human(state: State) -> State:
    """Wait for human input during reinitiation."""
    return state

def reinitiate_decision_complete(state: State) -> State:
    """Complete the leave application process."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    last = state["messages"][-1].content if state["messages"] else ""

    if state.get("is_error", False) or t["submitted_title"].lower() in last.lower():
        return {
            **state,
            "action": None,
            "current_step": None,
            "widget": None,                   
            "available_leave_types": None,
            "selected_leave_type": None,
            "start_date": None,
            "end_date": None,
            "reason": None,
            "documents": None,
            "calendar_data": None,
            "restriction_data": None,
            "rejoining_date_iso": None,
            "applied_days": None,
            "annual_leave_details": None,
            "is_error": False
        }

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=t["process_completed"])],
        "action": None,
        "current_step": None,
        "widget": None,                      
        "available_leave_types": None,
        "selected_leave_type": None,
        "start_date": None,
        "end_date": None,
        "reason": None,
        "documents": None,
        "calendar_data": None,
        "restriction_data": None,
        "rejoining_date_iso": None,
        "applied_days": None,
        "annual_leave_details": None,
        "is_error": False
    }


def cancel_decision_human(state: State) -> State:
    """Wait for human input during cancellation."""
    return state

def cancel_decision_complete(state: State) -> State:
    """Finalize the cancellation and display the widget."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    reason = state.get("reason", "")

    if reason:
        final_msg = t["cancel_complete_with_reason"].format(reason=reason)
    else:
        final_msg = t["cancel_complete"]

    widget = {
        "type": "card",
        "status": "cancelled-req",
        "title": "Your leave request has been cancelled.",
        "message": t["cancelled_message"]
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

def withdraw_decision_human(state: State) -> State:
    """Wait for human input during withdrawal."""
    return state

def withdraw_decision_complete(state: State) -> State:
    """Finalize the withdrawal and display the widget."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    reason = state.get("reason", "")

    if reason:
        # final_msg = t["withdraw_complete_with_reason"].format(reason=reason)
        final_msg="Withdrawal request completed with reason"
    else:
        # final_msg = t["withdraw_complete"]
        final_msg="Withdrawal request completed"

    widget = {
        "type": "card",
        "status": "withdrawn-req",
        # "title": t["withdrawn_title"],
        "title": "Your leave request has been withdrawn",
        # "message": t["withdrawn_message"]
        "message": "Withdrawal request completed"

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

def route_action(state: State) -> str:
    """Route based on the action set by the analyzer."""
    action = state.get("action", "out_of_scope")
    logger.info(f"Routing action: {action}")
    if action == "error":
        return "action_error"
    elif action == "task_related":
        return "task_agent"
    elif action == "cancel":
        return "cancel_decision_making"
    elif action == "withdraw":
        return "withdraw_decision_making"
    elif action == "reinitiate":
        return "reinitiate_decision_making"
    return "out_of_scope_agent"
def action_error_agent(state: State) -> State:
    return state

builder = StateGraph(State)
builder.add_node("analyzer", analyzer)
builder.add_node("task_agent", task_agent)
builder.add_node("out_of_scope_agent", out_of_scope_agent)
builder.add_node("cancel_decision_making", cancel_decision_making)
builder.add_node("cancel_decision_human", cancel_decision_human)
builder.add_node("cancel_decision_complete", cancel_decision_complete)
builder.add_node("withdraw_decision_making", withdraw_decision_making)
builder.add_node("withdraw_decision_human", withdraw_decision_human)
builder.add_node("withdraw_decision_complete", withdraw_decision_complete)
builder.add_node("reinitiate_decision_making", reinitiate_decision_making)
builder.add_node("reinitiate_decision_human", reinitiate_decision_human)
builder.add_node("reinitiate_decision_complete", reinitiate_decision_complete)
builder.add_node("action_error", action_error_agent)
builder.add_edge("action_error", END)

builder.set_entry_point("analyzer")

builder.add_conditional_edges(
    "analyzer",
    route_action,
    {
        "task_agent": "task_agent",
        "out_of_scope_agent": "out_of_scope_agent",
        "cancel_decision_making": "cancel_decision_making",
        "withdraw_decision_making": "withdraw_decision_making",
        "reinitiate_decision_making": "reinitiate_decision_making",
        "action_error": "action_error"
    }
)
def route_reinitiate_decision_making(state: State) -> str:
    current_step = state.get("current_step")
    if current_step == "collect_response":
        return "reinitiate_decision_human"
    elif current_step == "complete":
        return "reinitiate_decision_complete"
    else:
        return END
def route_cancel_decision_making(state: State) -> str:
    current_step = state.get("current_step")
    if current_step == "collect_response":
        return "cancel_decision_human"
    elif current_step == "complete":
        return "cancel_decision_complete"
    else:
        return END

def route_withdraw_decision_making(state: State) -> str:
    current_step = state.get("current_step")
    if current_step == "collect_response":
        return "withdraw_decision_human"
    elif current_step == "complete":
        return "withdraw_decision_complete"
    else:
        return END

builder.add_conditional_edges(
    "cancel_decision_making",
    route_cancel_decision_making,
    {
        "cancel_decision_human": "cancel_decision_human",
        "cancel_decision_complete": "cancel_decision_complete",
        END: END
    }
)

builder.add_conditional_edges(
    "withdraw_decision_making",
    route_withdraw_decision_making,
    {
        "withdraw_decision_human": "withdraw_decision_human",
        "withdraw_decision_complete": "withdraw_decision_complete",
        END: END
    }
)
builder.add_conditional_edges(
    "reinitiate_decision_making",
    route_reinitiate_decision_making,
    {
        "reinitiate_decision_human": "reinitiate_decision_human",
        "reinitiate_decision_complete": "reinitiate_decision_complete",
        END: END
    }
)
builder.add_edge("cancel_decision_human", "cancel_decision_making")
builder.add_edge("cancel_decision_complete", END)
builder.add_edge("withdraw_decision_human", "withdraw_decision_making")
builder.add_edge("withdraw_decision_complete", END)
builder.add_edge("reinitiate_decision_human", "reinitiate_decision_making")
builder.add_edge("reinitiate_decision_complete", END)
builder.add_edge("task_agent", END)
builder.add_edge("out_of_scope_agent", END)

memory = MemorySaver()
graph = builder.compile(
    checkpointer=memory,
    interrupt_after=["cancel_decision_human", "withdraw_decision_human","reinitiate_decision_human"]
)