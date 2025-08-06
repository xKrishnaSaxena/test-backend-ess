import os
from langsmith import traceable
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from state import State
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from leave.agents.leave_agents import (leave_application, leave_human, leave_complete, leave_router)
from general.agents.general_agents import (rag, small_talk, payslip_retrieval, out_of_scope, list_payroll_months, yearly_payroll, get_paymap_period)
from payroll.agents.payroll_agents import (payroll_router, display_payroll_table, display_salary_structure, modify_payroll_table, compare_payroll_table, compare_payroll_graph, payroll_out_of_scope, route_payroll_action)
from reimbursement.agents.reimbursement_agents import (reimbursement_router, reimbursement_application, reimbursement_human, reimbursement_complete)
from my_request_graph.chat_req_graph import graph as graph_req
from team_approve_graph.chat_approv_graph import graph as graph_approv
from config.logging_config import logger
from config.llm_config import llm
from graphs import router as graph_router
from routes import setup_routes  

@traceable
def analyzer(state: State):
    # Handle leave application steps
    if state.get("current_step") in [
        "start",
        "collect_combined_input",
        "collect_reason_and_document",
        "collect_annual_leave_details",  
        "confirm_application",
    ]:
        return {
            "messages": state["messages"],
            "widget": state.get("widget"),
            "action": "leave_application",
            "current_step": state["current_step"],
            "selected_leave_type": state.get("selected_leave_type"),
            "start_date": state.get("start_date"),
            "end_date": state.get("end_date"),
            "reason": state.get("reason"),
            "is_error": state.get("is_error", False),
            "available_leave_types": state.get("available_leave_types"),
            "documents": state.get("documents"),
            "calendar_data": state.get("calendar_data"),
            "restriction_data": state.get("restriction_data"),
            "applied_days": state.get("applied_days"),  
            "annual_leave_details": state.get("annual_leave_details"),  
            "month": None,
            "year": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None
        }

    # Handle reimbursement application steps
    if state.get("current_step") in [
        "start",
        "collect_category_period_amount",
        "collect_documents_and_reason",
        "confirm_application",
    ]:
        return {
            "messages": state["messages"],
            "widget": state.get("widget"),
            "action": "reimbursement_application",
            "current_step": state.get("current_step"),
            "selected_category": state.get("selected_category"),
            "period_year": state.get("period_year"),
            "period_month": state.get("period_month"),
            "claim_amount": state.get("claim_amount"),
            "reason": state.get("reason"),
            "is_error": state.get("is_error", False),
            "available_categories": state.get("available_categories"),
            "documents": state.get("documents"),
            "month": None,
            "year": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "applied_days": None,
            "annual_leave_details": None
        }

    conversation_history = "\n".join(
        [f"Human: {msg.content}" if isinstance(msg, HumanMessage) else f"Assistant: {msg.content}"
         for msg in state["messages"]]
    )
    user_query = state["messages"][-1].content.strip()
    
    # Employee data triggers
    triggers_employee = ["my name", "employee name", "my data", "what is my name", "show me my employee details", "show me my employee data"]
    for trig in triggers_employee:
        if trig in user_query.lower():
            return {
                "messages": state["messages"],
                "action": "small_talk",
                "month": None,
                "year": None,
                "widget": None,
                "show_table": False,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }

    # Payslip keywords check
    payslip_keywords = ["payslip", "pay slip", "salary slip", "pay statement", "salary statement"]
    is_payslip_request = any(keyword in user_query.lower() for keyword in payslip_keywords)

    if is_payslip_request:
        return {
            "messages": state["messages"],
            "action": "payslip_retrieval",
            "month": None,
            "year": None,
            "widget": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "applied_days": None,  
            "annual_leave_details": None  
        }

    
    prompt = f"""
Classify the user's latest message into EXACTLY one of these categories:

1. "out_of_scope" if the message is outside payroll, employee data, company policies or Saudi labor law entirely, or if the user is comparing policies between Saudi labor law and company policies (strictly restrict this).

2. "payslip,<month>,<year>" or "payslip,<month>" or "payslip" if the user explicitly requests a payslip (e.g., "get my payslip", "show payslip for June").

3. "payroll" if the user asks for a payroll visualization, such as a detailed salary breakdown table, visualization of salary structure, modified table, or comparison between months (e.g., "show salary breakdown", "compare July and August","show me my salary structure").

4. "small_talk,<month>,<year>" or "small_talk,<month>" or "small_talk"
   for casual talk, greetings, user employment details, conversational user related payroll questions or conversational user salary structure related questions (e.g., "what's my net pay", "what are my deductions", "how is my basic salary calculated","how is gosi calculated") without requesting a visualization.

5. "rag" if the user specifically asks for company policies, rules or Saudi labor law details (e.g., "what's the rule about overtime").

6. "list_payroll_months,<year>" or "list_payroll_months" if the user asks which months have payroll data, to list payroll months for a specific year, or to show available payroll months.

7. "yearly_payroll,<year>" or "yearly_payroll" if the user asks for aggregated payroll data for an entire year (e.g., "total salary for last year", "show my total deductions for 2025").

8. "paymap_period,<year>" or "paymap_period" if the user asks for the start and end dates of their salary structure or paymap period (e.g., "What is my paymap period for 2025?", "When does my current salary structure start and end?"). Include the year if specified in the query, otherwise omit it.

9. "leave" if the user requests to start a leave application process (e.g., "I want to apply for a leave", "submit a leave request").

10. "reimbursement" if the user requests to start a reimbursement application process (e.g., "I want to apply for a reimbursement", "submit a reimbursement request", "I need to claim expenses", "reimburse my travel costs").

If the user mentions a month or year in their query, include it in the classification for "payslip" or "small_talk". For "payroll", "list_payroll_months", "yearly_payroll", and "paymap_period", include the year if specified, otherwise omit it. If the query asks about payroll details (like earnings, deductions, net pay) without specifying a visualization, classify it as "small_talk".

Conversation so far:
{conversation_history}

User's Latest Message:
{user_query}
"""
    
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        intent_str = response.content.strip().lower()
        logger.info(f"[analyzer] classification: {intent_str}")

        intent_parts = intent_str.split(',')
        action = intent_parts[0].strip()

        if action == "payslip":
            month = intent_parts[1].strip() if len(intent_parts) > 1 else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 else None
            messages = state["messages"] + [AIMessage(content=(
                "Retrieving your payslip..."
                if state.get("language", "en") == "en"
                else "جارٍ استرجاع قسيمة راتبك..."
            ))]
            return {
                "messages": messages,
                "action": "payslip_retrieval",
                "month": month,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "payroll":
            return {
                "messages": state["messages"],
                "action": "payroll_router",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "small_talk":
            month = intent_parts[1].strip() if len(intent_parts) > 1 else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 else None
            return {
                "messages": state["messages"],
                "action": "small_talk",
                "month": month,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "rag":
            return {
                "messages": state["messages"],
                "action": "rag",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "paymap_period":
            year = intent_parts[1].strip() if len(intent_parts) > 1 else None
            return {
                "messages": state["messages"],
                "action": "paymap_period",
                "month": None,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "out_of_scope":
            return {
                "messages": state["messages"],
                "action": "out_of_scope",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "list_payroll_months":
            year = intent_parts[1].strip() if len(intent_parts) > 1 else None
            return {
                "messages": state["messages"],
                "action": "list_payroll_months",
                "month": None,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "yearly_payroll":
            year = intent_parts[1].strip() if len(intent_parts) > 1 else None
            return {
                "messages": state["messages"],
                "action": "yearly_payroll",
                "month": None,
                "year": year,
                "show_table": False,
                "widget": None,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "leave":
            return {
                "messages": state["messages"],
                "action": "leave_router",
                "month": None,
                "year": None,
                "widget": None,
                "show_table": False,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
        elif action == "reimbursement":
            return {
                "messages": state["messages"],
                "action": "reimbursement_router",
                "month": None,
                "year": None,
                "widget": None,
                "show_table": False,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,
                "annual_leave_details": None
            }
        else:
            return {
                "messages": state["messages"],
                "action": "small_talk",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "applied_days": None,  
                "annual_leave_details": None  
            }
    except Exception as e:
        logger.error(f"Error in analyzer: {e}")
        return {
            "messages": state["messages"],
            "action": "small_talk",
            "month": None,
            "year": None,
            "show_table": False,
            "show_graph": False,
            "widget": None,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "applied_days": None,  
            "annual_leave_details": None  
        }
            
builder = StateGraph(State)
builder.add_node("analyzer", analyzer)
builder.add_node("rag", rag)
builder.add_node("payslip_retrieval", payslip_retrieval)
builder.add_node("leave_application", leave_application)
builder.add_node("leave_router", leave_router)
builder.add_node("leave_human", leave_human)
builder.add_node("leave_complete", leave_complete)
builder.add_node("small_talk", small_talk)
builder.add_node("out_of_scope", out_of_scope)
builder.add_node("list_payroll_months", list_payroll_months)
builder.add_node("yearly_payroll", yearly_payroll)
builder.add_node("paymap_period", get_paymap_period)
builder.add_node("payroll_router", payroll_router)
builder.add_node("display_payroll_table", display_payroll_table)
builder.add_node("display_salary_structure", display_salary_structure)
builder.add_node("modify_payroll_table", modify_payroll_table)
builder.add_node("compare_payroll_table", compare_payroll_table)
builder.add_node("compare_payroll_graph", compare_payroll_graph)
builder.add_node("payroll_out_of_scope", payroll_out_of_scope)
builder.add_node("reimbursement_router", reimbursement_router)
builder.add_node("reimbursement_application", reimbursement_application)
builder.add_node("reimbursement_human", reimbursement_human)
builder.add_node("reimbursement_complete", reimbursement_complete)
builder.set_entry_point("analyzer")

def route_action(state: State) -> str:
    valid_actions = [
        "payslip_retrieval",
        "rag",
        "leave_application",
        "small_talk",
        "out_of_scope",
        "list_payroll_months",
        "yearly_payroll",
        "paymap_period",
        "payroll_router",
        "leave_router",
        "reimbursement_router",
        "reimbursement_application"  
    ]
    action = state.get("action")
    
    if action in valid_actions:
        logger.info(f"[route_action] Routing to action: {action}")
        return action
    else:
        logger.warning(f"[route_action] Unexpected action '{action}', defaulting to 'small_talk'")
        return "small_talk"

builder.add_conditional_edges(
    "analyzer",
    route_action,
    ["payslip_retrieval", "rag", "leave_router", "reimbursement_router", "small_talk", "out_of_scope", "list_payroll_months", "yearly_payroll", "paymap_period", "payroll_router", "leave_application", "reimbursement_application"]
)
def leave_route_condition(state: State) -> str:
    if state.get("action") == "leave_application":
        return "leave_application"
    return END
def reimbursement_route_condition(state: State) -> str:
    if state.get("action") == "reimbursement_application":
        return "reimbursement_application"
    return END

builder.add_conditional_edges(
    "leave_router",
    leave_route_condition,
    {
        "leave_application": "leave_application",
        END: END
    }
)

builder.add_conditional_edges(
    "reimbursement_router",
    reimbursement_route_condition, 
    {
        "reimbursement_application": "reimbursement_application",
        END: END
    }
)

builder.add_conditional_edges(
    "payroll_router",
    route_payroll_action,
    ["display_payroll_table", "display_salary_structure", "modify_payroll_table", "compare_payroll_table", "compare_payroll_graph", "payroll_out_of_scope"]
)

builder.add_edge("payslip_retrieval", END)
builder.add_edge("rag", END)
builder.add_edge("leave_complete", END)
builder.add_edge("reimbursement_complete", END)
builder.add_edge("out_of_scope", END)
builder.add_edge("small_talk", END)
builder.add_edge("list_payroll_months", END)
builder.add_edge("yearly_payroll", END)
builder.add_edge("paymap_period", END)  
builder.add_edge("leave_application", "leave_human")
builder.add_edge("leave_human", "leave_application")
builder.add_edge("reimbursement_application", "reimbursement_human")
builder.add_edge("reimbursement_human", "reimbursement_application")
builder.add_conditional_edges(
    "leave_application",
    lambda st: "leave_complete" if st.get("current_step") == "complete" else "leave_human",
    ["leave_complete", "leave_human"]
)
builder.add_conditional_edges(
    "reimbursement_application",
    lambda st: "reimbursement_complete" if st.get("current_step") == "complete" else "reimbursement_human",
    ["reimbursement_complete", "reimbursement_human"]
)

memory = MemorySaver()
graph: CompiledStateGraph = builder.compile(checkpointer=memory, interrupt_after=["leave_human", "reimbursement_human"])

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://ai.dev.zoolwork.com", "https://ess8.dev.zoolwork.com", "http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

setup_routes(app, graph, graph_req, graph_approv)

app.include_router(graph_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)