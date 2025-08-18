from langchain_core.messages import HumanMessage, AIMessage
from state import State
from langsmith import traceable
from config.logging_config import logger
from config.llm_config import llm
from config.translations_config import load_translations
from langgraph.types import interrupt
from datetime import datetime, timedelta
from reimbursement.utils.api_utils import fetch_reimbursement_categories, submit_reimbursement_application
translations = load_translations()

@traceable
def reimbursement_router(state: State) -> State:
    user_input = state["messages"][-1].content.strip()
    language = state.get("language", "en")
    prompt = f"""
Classify the user's reimbursement-related request into one of the following categories:

- reimbursement_application: if the user wants to apply for a reimbursement.
- done: if the user is confirming completion or acknowledgment related to reimbursement.
- other: for any other reimbursement-related requests.

User's message: {user_input}

Respond with only one of these values: reimbursement_application, done, or other.
Do not add quotes, punctuation, or any other text
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    reimbursement_action = response.content.strip().lower()
    if reimbursement_action == "reimbursement_application":
        return {
            **state,
            "action": "reimbursement_application",
            "current_step": "start",
            "selected_category": None,
            "period_year": None,
            "period_month": None,
            "claim_amount": None,
            "reason": None,
            "documents": None,
            "available_categories": None,
            "is_error": False
        }
    else:
        reply = (
            "Sorry, that reimbursement-related feature is not yet available."
            if language == "en"
            else "عذراً، ميزة الاسترداد غير متاحة بعد."
        )
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "action": None
        }

def classify_input(step, user_input, state):
    """Classify user input as expected format or question."""
    language = state.get("language", "en")
    prompt = f"""
    You are assisting with a reimbursement application. The current step is: {step}.
    The user said: "{user_input}"
    The language is: {language}
    Based on the step, determine if the user is providing the expected input or asking a question.
    For each step, the expected input is:
    - collect_category_period_amount: 'categoryIndex,period,amount' (e.g., '1,May 2023,1000')
    - collect_documents_and_reason: 'reason,documentId,documentType,thumbnailId' or 'none' (e.g., 'Medical expense,doc123,pdf,thumb456' or 'none')
    - confirm_application: 'yes' or 'no' (or 'نعم'/'لا' for Arabic)
    Respond with 'expected' if it's the expected input, or 'question' if it's a question or unrelated input.
    """
    response = llm.invoke([HumanMessage(content=prompt)]).content.strip().lower()
    logger.info(f"Classification for step '{step}', input '{user_input}': {response}")
    return response

def handle_question(step, question, state):
    """Handle user questions about reimbursement policies."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["reimbursement"], **translations_arr["common"]}

    try:
        REIMBURSEMENT_API_TOKEN = state["token"] if state["token"].lower().startswith("bearer ") else f"Bearer {state['token']}"
        company_id = state.get("company_id", "3a191c9d-64cd-7600-c591-e2c5663f9b75")
        employee_id = state.get("employee_id", "3a1920cd-3590-6bf8-d7a1-5210e1f0bf10")
        categories = fetch_reimbursement_categories(company_id, employee_id, REIMBURSEMENT_API_TOKEN)
        reimbursement_data_str = (
            (t["available_reimbursement_types"] + ":\n\n") +
            "\n\n".join([
                f"{reimb['name'][language]['name']}:\n"
                f"- {t['grant_amount']}: {reimb['grantAmount']} SAR\n"
                f"- {t['active']}: {reimb.get('isActive', True)}"
                for paymap in categories for reimb in paymap.get("reimbursements", []) if reimb.get("isActive", True)
            ])
        )
    except Exception as e:
        logger.error(f"Error fetching reimbursement data: {e}")
        reimbursement_data_str = t["unable_to_fetch"]

    context = f"""
You are assisting with a reimbursement application process. The current step is: {step}.
Language: {language}
**User's Question:**
"{question}"
**Reimbursement Data (if needed):**
{reimbursement_data_str}
**Instructions:**
- Answer the question concisely in the specified language.
- Use the reimbursement data if relevant (e.g., for questions about reimbursement types or limits).
- For balance queries, respond with: "{t['balance_unavailable']}"
- For document requirements, use the reimbursement data to specify if uploads are needed.
- For unrelated questions (e.g., employee ID, payroll), respond with: "{t['complete_reimbursement_first']}"
- Provide the answer as plain text, without any JSON formatting or code blocks.
"""
    response = llm.invoke([HumanMessage(content=context)]).content.strip()
    logger.info(f"LLM response: {response}")
    return response or t["error_processing_question"]

@traceable
def reimbursement_application(state: State) -> State:
    """Main function to handle the reimbursement application process in three steps."""
    raw = state["token"]
    REIMBURSEMENT_API_TOKEN = raw if raw.lower().startswith("bearer ") else f"Bearer {raw}"

    step = state.get("current_step", "start")
    msgs = state["messages"]
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["reimbursement"], **translations_arr["common"]}

    company_id = '3a191c9d-64cd-7600-c591-e2c5663f9b75'
    employee_id = '3a1920cd-3590-6bf8-d7a1-5210e1f0bf10'

    ### STEP: START
    if step == "start":
        try:
            raw_paymaps = fetch_reimbursement_categories(company_id, employee_id, REIMBURSEMENT_API_TOKEN)
            active = []
            idx = 1
            for paymap in raw_paymaps:
                for reimb in paymap.get("reimbursements", []):
                    active.append({
                        "idx": idx,
                        "name": reimb["name"][language]["name"],
                        "id": reimb["id"],
                        "reimbursement_data": reimb
                    })
                    idx += 1
            if not active:
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t["no_active_reimbursements"])],
                    "current_step": "complete",
                    "is_error": True
                }
            widget = {
                "type": "reimbursement_step1",
                "category_dropdown": {
                    "type": "dropdown",
                    "title": t["select_category"],
                    "options": [{"label": cat["name"], "value": str(cat["idx"])} for cat in active]
                },
                "period_input": {
                    "type": "input",
                    "inputType": "text",
                    "title": t["enter_period"],
                    "placeholder": "e.g., May 2023"
                },
                "amount_input": {
                    "type": "input",
                    "inputType": "number",
                    "title": t["enter_amount"],
                    "suffix": "SAR"
                }
            }
            prompt = t.get("select_category_period_amount_prompt", "Please select a reimbursement category, period, and amount, or type 'cancel' to abort.")
            return {
                **state,
                "messages": msgs + [AIMessage(content=prompt)],
                "widget": widget,
                "current_step": "collect_category_period_amount",
                "available_categories": active,
                "is_error": False
            }
        except Exception as e:
            logger.error(f"Error in start step: {e}")
            return {
                **state,
                "messages": msgs + [AIMessage(content=t["error_fetching_categories"])],
                "current_step": "complete",
                "is_error": True
            }

    user_input = msgs[-1].content.strip().lower()
    raw_input = msgs[-1].content.strip() 
    if user_input == "cancel":
        widget = {
            "type": "card",
            "title": t["canceled_title"],
            "details": {"Message": t["canceled_message"]}
        }
        return {
            **state,
            "messages": msgs + [AIMessage(content=t["reimbursement_canceled"])],
            "widget": widget,
            "current_step": "complete",
            "is_error": False
        }

    ### STEP 1: COLLECT CATEGORY, PERIOD, AND AMOUNT
    if step == "collect_category_period_amount":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
                parts = user_input.split(",")
                if len(parts) != 3:
                    raise ValueError("invalid_format")
                category_idx, period_str, amount_str = [p.strip() for p in parts]
                category_idx = int(category_idx)
                amount = float(amount_str)
                period_dt = datetime.strptime(period_str, "%B %Y")
                year = period_dt.year
                month = period_dt.month

                active = state["available_categories"]
                selected_category = next(cat for cat in active if cat["idx"] == category_idx)

                state_update = {
                    "selected_category": selected_category,
                    "period_year": year,
                    "period_month": month,
                    "claim_amount": amount,
                }

                widget = {
                    "type": "reimbursement_step2",
                    "file": {
                        "type": "upload",
                        "title": t["upload_documents"],
                        "buttonText": t["attach_file"],
                    },
                    "textarea": {
                        "type": "textarea",
                        "title": t["enter_reason_optional"],
                        "placeholder": t["enter_reason"]
                    }
                }
                prompt = t.get("upload_documents_and_reason_prompt", "Please provide document details in the format: id,filename,filetype,fileextension,description,reason (or 'none' if no documents/reason, or 'reason,none' for reason without documents).")
                return {
                    **state,
                    **state_update,
                    "messages": msgs + [AIMessage(content=prompt)],
                    "widget": widget,
                    "current_step": "collect_documents_and_reason",
                    "is_error": False
                }
            except ValueError as e:
                error_msg = t.get(str(e), "Invalid input format. Please provide: categoryIndex,period,amount (e.g., '1,May 2023,1000').")
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=error_msg)],
                    "is_error": False
                }
            except Exception as e:
                logger.error(f"Error in collect_category_period_amount: {e}")
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t.get("error_processing_input", "Error processing your input. Please try again."))],
                    "is_error": False
                }
        elif classification == "question":
            answer = handle_question(step, raw_input, state)
            prompt = t.get("select_category_period_amount_prompt", "Please select a reimbursement category, period, and amount, or type 'cancel' to abort.")
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {prompt}")],
                "is_error": False
            }

    ### STEP 2: COLLECT DOCUMENTS AND REASON
    if step == "collect_documents_and_reason":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
                parts = raw_input.split(",")

                reason = parts[0].strip()
                if not reason:
                    raise ValueError("missing_reason")

                documents = []
                if len(parts) == 1:
                    documents = []
                elif len(parts) == 6:
                    _, filename, filetype_str, fileextension, description, _ = [f.strip() for f in parts]
                    try:
                        filetype = int(filetype_str)
                    except ValueError:
                        raise ValueError("invalid_filetype")
                    documents = [{
                        "id": None, 
                        "fileName": filename,
                        "fileType": filetype,
                        "fileExtension": fileextension,
                        "description": description,
                    }]
                else:
                    raise ValueError("invalid_document_format")

                state_update = {
                    "reason": reason,
                    "documents": documents,
                }

                category_name = state["selected_category"]["name"]
                period = datetime(
                    year=state["period_year"],
                    month=state["period_month"],
                    day=1
                ).strftime("%B %Y")
                amount = state["claim_amount"]

                summary_rows = [
                    [t["employee_name"], "Abdul Kadhar"],
                    [t["reimbursement_category"], category_name],
                    [t["period"], period],
                    [t["amount"], f"{amount} SAR"],
                ]
                if documents:
                    summary_rows.append([t["document"], documents[0]["fileName"]])
                summary_rows.append([t["reason"], reason])

                widget = {
                    "type": "reimbursement_step3",
                    "table": {
                        "type": "table",
                        "title": t.get("review_and_apply", "Step: 03 - Review & Apply"),
                        "rows": summary_rows
                    },
                    "confirm": {
                        "type": "confirm",
                        "message": t.get(
                            "confirm_application_prompt",
                            "Would you like to apply this reimbursement, or would you like to make changes?"
                        )
                    }
                }

                return {
                    **state,
                    **state_update,
                    "messages": msgs + [AIMessage(content=t["confirm_prompt"])],
                    "widget": widget,
                    "current_step": "confirm_application",
                    "is_error": False
                }

            except ValueError as e:
                if str(e) == "missing_reason":
                    error_msg = " A reason is required. Please start with your reason."
                else:
                    error_msg = t.get(
                        str(e),
                        "Invalid format. Please provide: reason or reason,filename,filetype,file extension,description."
                    )
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=error_msg)],
                    "is_error": False
                }

            except Exception as e:
                logger.error(f"Error in collect_documents_and_reason: {e}")
                return {
                    **state,
                    "messages": msgs + [
                        AIMessage(
                            content=t.get(
                                "error_processing_input",
                                "Error processing your input. Please try again."
                            )
                        )
                    ],
                    "is_error": False
                }

        elif classification == "question":
            answer = handle_question(step, raw_input, state)
            prompt = "Please start with your reason (required), then any document info: reason,filename,filetype,fileextension,description (or just reason if no docs)."
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {prompt}")],
                "is_error": False
            }


    ### STEP 3: CONFIRM APPLICATION
    if step == "confirm_application":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            yes_responses = ["yes", "نعم"]
            no_responses = ["no", "لا"]
            if any(word in user_input for word in yes_responses):
                try:
                    period_dt = datetime(state["period_year"], state["period_month"], 1)
                    reimbursement_period = period_dt.strftime("%Y-%m-%dT00:00:00Z")
                    next_month_last_day = datetime(state["period_year"], state["period_month"] + 2, 1) - timedelta(days=1)
                    release_on = next_month_last_day.strftime("%Y-%m-%dT00:00:00Z")

                    payload = {
                        "employeeId": employee_id,
                        "reimbursementId": state["selected_category"]["id"],
                        "reimbursementTypeId": state["selected_category"]["reimbursement_data"]["type"]["id"],
                        "reimbursementPeriod": reimbursement_period,
                        "releaseOn": release_on,
                        "appliedAmount": state["claim_amount"],
                        "approvedAmount": state["claim_amount"],
                        "isPartOfSalaryStructure": True,
                        "reimbursementRemarks": state["reason"],
                        "uploadDocuments": state["documents"],
                    }

                    status, result = submit_reimbursement_application(company_id, payload, REIMBURSEMENT_API_TOKEN)
                    if status >= 400:
                        msg = result.get("error", t["error_submitting"])
                        raise Exception(msg)

                    widget = {
                        "card": {
                            "type": "card",
                            "title": t["submitted_title"],
                            "details": {
                                t["category"]: state["selected_category"]["name"],
                                t["period"]: period,
                                t["applied_amount"]: f"{state['claim_amount']} SAR",
                            }
                        }
                    }
                    return {
                        **state,
                        "messages": msgs + [AIMessage(content=t["reimbursement_submitted"])],
                        "widget": widget,
                        "current_step": "complete",
                        "is_error": False
                    }
                except Exception as e:
                    logger.error(f"Error submitting reimbursement: {e}")
                    return {
                        **state,
                        "messages": msgs + [AIMessage(content=t["error_submitting"])],
                        "current_step": "complete",  # Fixed typo from "damage" to "complete"
                        "is_error": True
                    }
            elif any(word in user_input for word in no_responses):
                widget = {
                    "type": "card",
                    "title": t["canceled_title"],
                    "details": {"Message": t["canceled_message"]}
                }
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t["reimbursement_aborted"])],
                    "current_step": "complete",
                    "widget": widget,
                    "is_error": False
                }
            else:
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t["invalid_confirmation"])],
                    "is_error": False
                }
        elif classification == "question":
            answer = handle_question(step, raw_input, state)
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {t['confirm_prompt']}")],
                "is_error": False
            }

    ### FALLBACK
    return {
        **state,
        "messages": msgs + [AIMessage(content=t.get("fallback_error", "An unexpected error occurred. Please try again."))],
        "current_step": "complete",
        "is_error": True
    }
    
def reimbursement_human(state: State) -> State:
    user_text = interrupt(value="user")
    return {
        **state,
        "messages": state["messages"] + [HumanMessage(content=user_text)],
        "is_error": state.get("is_error", False)
    }

def reimbursement_complete(state: State) -> State:
    """Complete the reimbursement application process."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["reimbursement"], **translations_arr["common"]}
    last = state["messages"][-1].content if state["messages"] else ""
    if state.get("is_error", False) or t["submitted_title"].lower() in last.lower():
        return {
            **state,
            "action": None,
            "current_step": None,
            "selected_category": None,
            "period_year": None,
            "period_month": None,
            "claim_amount": None,
            "reason": None,
            "documents": None,
            "available_categories": None,
            "is_error": False
        }
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=t["process_completed"])],
        "action": None,
        "current_step": None,
        "selected_category": None,
        "period_year": None,
        "period_month": None,
        "claim_amount": None,
        "reason": None,
        "documents": None,
        "available_categories": None,
        "is_error": False
    }