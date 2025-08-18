import json
import re
from datetime import datetime, timedelta
from langchain_core.messages import HumanMessage, AIMessage
from state import State
from langsmith import traceable
from langgraph.types import interrupt
from config.logging_config import logger
from config.llm_config import llm
from config.translations_config import load_translations
from leave.utils.api_utils import fetch_leave_types,fetch_calendar,fetch_restriction,submit_leave_application
from leave.utils.helper_functions import format_calendar,fetch_data,map_leave_types


translations = load_translations()

@traceable
def leave_router(state: State) -> State:
    user_input = state["messages"][-1].content.strip()
    language = state.get("language", "en")
    lower = user_input.lower().strip()

    # --- 1) Fast-path for cancel/abort in both EN/AR ---
    cancel_phrases_en = {"cancel", "stop", "exit", "abort", "nevermind", "never mind"}
    cancel_phrases_ar = {"الغاء", "إلغاء", "لا", "الغ", "تراجع"}  # include common variants/typos
    if lower in cancel_phrases_en or lower in cancel_phrases_ar:
        msg = "Okay, cancelled." if language == "en" else "تم الإلغاء."
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=msg)],
            "action": None,
            "current_step": None
        }

    # --- 2) Ask LLM to classify intent ---
    prompt = f"""
Classify the user's leave-related request into one of the following categories:

- leave_application: if the user wants to apply for a leave.
- done: if the user is confirming completion or acknowledgment related to leave.
- other: for any other leave-related requests.

User's message: {user_input}

Respond with only one of these values: leave_application, done, or other.
Do not add quotes, punctuation, or any other text.
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    leave_action = (response.content or "").strip().lower()

    # --- 3) Harden the classification result ---
    if leave_action not in {"leave_application", "done", "other"}:
        leave_action = "other"

    if leave_action == "leave_application":
        return {
            **state,
            "action": "leave_application",
            "current_step": "start",
            "selected_leave_type": None,
            "start_date": None,
            "end_date": None,
            "reason": None,
            "documents": None,
            "calendar_data": None,
            "restriction_data": None,
            "is_error": False,
            "available_leave_types": None,
            "applied_days": None,
            "annual_leave_details": None
        }
    elif leave_action == "done":
        msg = (
            "All set. If you want to apply for leave, say 'apply for leave'."
            if language == "en"
            else "تم. إذا كنت تريد تقديم إجازة، قل 'تقديم إجازة'."
        )
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=msg)],
            "action": None,
            "current_step": None
        }
    else:
        # Neutral fallback (avoid 'feature not available')
        msg = (
            "How can I help with leave today? You can say, for example, 'apply for leave'."
            if language == "en"
            else "كيف يمكنني مساعدتك بشأن الإجازات اليوم؟ يمكنك القول مثلاً: 'تقديم إجازة'."
        )
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=msg)],
            "action": None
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
        • Either CSV: 'leaveTypeNumber,DD MM YYYY,DD MM YYYY' (e.g., '1,01 01 2023,05 01 2023')
        • OR JSON string with keys at minimum: leaveTypeNumber, startDate, endDate.
          It may also contain: leaveTypeId, employeeLeaveTypeId, annualVacationRuleKSA (nullable),
          uploadFileIfLeaveExceeds, isRejoiningConfirmationRequired.

    - collect_reason_and_document:
        'DD MM YYYY,reason,uploadSegment'
        (e.g., '06 01 2023,Medical leave,doc123,pdf,doc.pdf' or 'none,Medical leave,none')

    - collect_annual_leave_details:
        JSON string from form (e.g., '{{"request_advanced_pay": true, ...}}')

    - confirm_application:
        'yes' or 'no' (or 'نعم'/'لا' for Arabic)

    Respond with 'expected' if it's the expected input, or 'question' if it's a question.
    """
    response = llm.invoke([HumanMessage(content=prompt)]).content.strip().lower()
    logger.info(f"Classification for step '{step}', input '{user_input}': {response}")
    return response


def handle_question(step, question, state):
    """Handle user questions about leave policies."""
    language = state.get("language", "en")
    company_id = state["company_id"]
    employee_id  = state["employee_id"]
    translations_arr  = translations.get(language, translations["en"])
    t = {**translations_arr["leave"], **translations_arr["common"]}

    try:
        LEAVE_API_TOKEN = state["token"] if state["token"].lower().startswith("bearer ") else f"Bearer {state['token']}"
        types = fetch_leave_types(company_id, employee_id, LEAVE_API_TOKEN)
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

def error_with_restart(state, msgs, t):
    restart_widget = {
        "restart": {
            "type": "confirmation",
            "title": t.get("something_went_wrong", "Something went wrong"),
            "options": [
                {"label": t.get("yes", "Yes"), "value": "Apply for leave"},
                {"label": t.get("no", "No"), "value": "cancel"}
            ]
        }
    }
    return {
        **state,
        "messages": msgs,
        "widget": restart_widget,
        "current_step": "error_restart",
        "is_error": True
    }


@traceable
def leave_application(state: State) -> State:
    """Main function to handle the leave application process."""
    raw = state["token"]
    company_id = state["company_id"]
    employee_id  = state["employee_id"]
    LEAVE_API_TOKEN = raw if raw.lower().startswith("bearer ") else f"Bearer {raw}"

    step = state.get("current_step", "start")
    print(step)
    msgs = state["messages"]
    language = state.get("language", "en")
    translations_arr  = translations.get(language, translations["en"])
    t = {**translations_arr["leave"], **translations_arr["common"]}

    ### STEP: START
    if step == "start":
        try:
            types = fetch_leave_types(company_id, employee_id, LEAVE_API_TOKEN)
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
                    "name": lt["leaveTypeName"].get(language, {}).get("name", "Unnamed Leave"),
                    "leaveTypeName": lt["leaveTypeName"],
                    "leaveTypeId": lt["leaveTypeId"],
                    "employeeLeaveTypeId": lt["id"],
                    "grantLimit": limit
                })
            if not active:
                return error_with_restart(
                    state,
                    msgs + [AIMessage(content=t.get("no_active_leave_types", "No active leave types found."))],
                    t
                )

            widget = {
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
            logger.error(f"Error in start step: {e}", exc_info=True)
            return error_with_restart(
                state,
                msgs + [AIMessage(content=t.get("error_fetching_leave_types", "Unable to load leave types. Please try again."))],
                t
            )

    raw_input  = msgs[-1].content.strip()
    user_input = raw_input.lower()

    if user_input == "cancel":
        widget = {
            "type": "card",
            "title": t["canceled_title"],
            "details": {"Message": t["canceled_message"]}
        }
        return {
            **state,
            "messages": msgs + [AIMessage(content=t["leave_canceled"])],
            "widget": widget,
            "current_step": "complete",
            "is_error": False
        }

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
                    end_s = (json_payload.get("endDate") or "").strip()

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
                        lt_id = json_payload.get("leaveTypeId")
                        if emp_lt_id:
                            selected = next((lt for lt in active if lt["employeeLeaveTypeId"] == emp_lt_id), None)
                        if selected is None and lt_id:
                            selected = next((lt for lt in active if lt["leaveTypeId"] == lt_id), None)

                    if selected is None:
                        raise ValueError("invalid_leave_type")

                    state["client_annualVacationRuleKSA"] = json_payload.get("annualVacationRuleKSA", None)
                    state["client_uploadFileIfLeaveExceeds"] = json_payload.get("uploadFileIfLeaveExceeds", None)
                    state["client_isRejoiningConfirmationRequired"] = json_payload.get("isRejoiningConfirmationRequired", None)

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

                start_dt = datetime.strptime(start_s.strip(), "%d %m %Y")
                end_dt = datetime.strptime(end_s.strip(), "%d %m %Y")
                if end_dt < start_dt:
                    raise ValueError("end_date_before_start")

                default_rj_dt = end_dt + timedelta(days=1)
                default_resumption_date = default_rj_dt.strftime("%d %m %Y")

                start_iso = start_dt.strftime("%Y-%m-%dT00:00:00.00")
                end_iso = end_dt.strftime("%Y-%m-%dT00:00:00.00")

                cal = fetch_calendar(
                    company_id,
                    employee_id,
                    selected["employeeLeaveTypeId"],
                    start_iso,
                    end_iso,
                    LEAVE_API_TOKEN,
                )
                res = fetch_restriction(
                    company_id,
                    employee_id,
                    selected["leaveTypeId"],
                    start_iso,
                    end_iso,
                    LEAVE_API_TOKEN,
                )
                applied_days = sum(1 for e in cal if e.get("isConsideredLeave"))
                table_data = format_calendar(cal, t)

                restrictions = (res or {}).get("employeeLeaveRestrictions", {}) or {}

                is_rejoin_required = restrictions.get("isRejoiningConfirmationRequired")
                if is_rejoin_required is None:
                    is_rejoin_required = bool(state.get("client_isRejoiningConfirmationRequired", False))

                upload_rule = restrictions.get("uploadFileIfLeaveExceeds")
                if upload_rule is None:
                    client_upload = state.get("client_uploadFileIfLeaveExceeds")
                    if isinstance(client_upload, dict):
                        upload_rule = {
                            "isAllowed": bool(client_upload.get("isAllowed", False)),
                            "limit": client_upload.get("limit", 0),
                        }
                    else:
                        upload_rule = {"isAllowed": False, "limit": 0}

                limit = int(upload_rule.get("limit", 0) or 0)
                requires_upload = bool(upload_rule.get("isAllowed", False)) and int(applied_days) > limit

                state_update = {
                    "selected_leave_type": selected,
                    "start_date": start_iso,
                    "end_date": end_iso,
                    "calendar_data": cal,
                    "restriction_data": res,
                    "applied_days": applied_days,
                    "is_rejoin_required": bool(is_rejoin_required),
                    "requires_upload": requires_upload,
                    "upload_limit": limit,
                }

                widget = {
                    "type": "file_upload",
                    "title": t["upload_document"],
                    "accept": [".pdf", ".jpg", ".png"],
                    "isRejoiningConfirmationRequired": bool(is_rejoin_required),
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
                    "is_error": False,
                }

            except ValueError as e:
                error_key = e.args[0]
                error_msg = t.get(error_key, "Please check your inputs and try again.")
                logger.error(f"ValueError in collect_combined_input: {error_key}")
                return error_with_restart(state, msgs + [AIMessage(content=error_msg)], t)
            except Exception as e:
                logger.error(f"Error in collect_combined_input: {e}", exc_info=True)
                return error_with_restart(
                    state,
                    msgs + [AIMessage(content=t.get("error_processing_selection", "We couldn’t process your selection. Please try again."))],
                    t
                )
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {t['select_leave_prompt']}")],
                "is_error": False,
            }

    ### STEP: COLLECT REASON AND DOCUMENT
    if step == "collect_reason_and_document":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
            
                parts = re.split(r'(?<!\\),', raw_input, maxsplit=2)
                if len(parts) < 3:
                    raise ValueError("invalid_reason_format")

                resump_in = parts[0].strip()
                reason_escaped = parts[1].strip()
                upload_part = parts[2].strip()

                reason = reason_escaped.replace("\\,", ",")
                state["reason"] = reason

                # Parse resumption date
                if resump_in.lower() == "none":
                    end_dt = datetime.fromisoformat(state["end_date"])
                    rj_dt = end_dt + timedelta(days=1)
                else:
                    try:
                        rj_dt = datetime.strptime(resump_in, "%d %m %Y")
                    except ValueError:
                        raise ValueError("invalid_resumption_date")

                state["rejoining_date_iso"] = rj_dt.strftime("%Y-%m-%dT00:00:00.00")

                # ---- Parse upload segment ----
                documents = []
                if upload_part.lower() == "none":
                    documents = []
                elif "|" in upload_part or ";" in upload_part:
                    # New multi-doc format: id|type|thumb;id2|type2|thumb2
                    segments = [seg for seg in upload_part.split(";") if seg.strip()]
                    for seg in segments:
                        triplet = seg.split("|")
                        if len(triplet) != 3:
                            raise ValueError("invalid_upload_segment")
                        doc_id, doc_type, thumbnail_id = [p.strip() for p in triplet]
                        if not doc_id or not doc_type or not thumbnail_id:
                            raise ValueError("invalid_upload_segment")
                        documents.append({
                            "documentId": doc_id,
                            "documentType": doc_type,
                            "thumbnailId": thumbnail_id
                        })
                else:
                    # Legacy single-doc CSV: id,type,thumb
                    doc_parts = [p.strip() for p in upload_part.split(",")]
                    if len(doc_parts) != 3:
                        raise ValueError("invalid_upload_segment")
                    doc_id, doc_type, thumbnail_id = doc_parts
                    documents = [{
                        "documentId": doc_id,
                        "documentType": doc_type,
                        "thumbnailId": thumbnail_id
                    }]

                state["documents"] = documents

                sd = datetime.fromisoformat(state["start_date"])
                ed = datetime.fromisoformat(state["end_date"])
                ad = datetime.now()
                rj = rj_dt

                def fmt(d):
                    return d.strftime("%d %m %Y")

                if state["selected_leave_type"]["leaveTypeName"]["en"]["name"].lower() == "annual leave":
                    restrictions_obj = (state.get("restriction_data") or {}).get("employeeLeaveRestrictions") or {}
                    rule_from_server = restrictions_obj.get("annualVacationRuleKSA")
                    rule = rule_from_server if rule_from_server is not None else state.get("client_annualVacationRuleKSA")

                    widget = {
                        "type": "form",
                        "title": t["annual_leave_details_title"],
                        "fields": [
                            {
                                "type": "checkbox",
                                "label": t["request_advanced_pay"],
                                "name": "request_advanced_pay",
                                "required": state["applied_days"] >= 5,
                                "value": f"{datetime.fromisoformat(state['start_date']).strftime('%d %m %Y')} - {datetime.fromisoformat(state['end_date']).strftime('%d %m %Y')}",
                                "note": t["advanced_pay_note"] if state["applied_days"] >= 5 else None
                            },
                            {"type": "date", "label": t["advanced_pay_start"], "name": "advanced_pay_start", "conditional": "request_advanced_pay"},
                            {"type": "date", "label": t["advanced_pay_end"], "name": "advanced_pay_end", "conditional": "request_advanced_pay"},
                            {"type": "checkbox", "label": t["request_air_ticket"], "name": "request_air_ticket", "required": False},
                            {
                                "type": "dropdown",
                                "label": t["trip_type"],
                                "name": "trip_type",
                                "options": [{"label": t["one_way"], "value": "1"}, {"label": t["round_trip"], "value": "2"}],
                                "conditional": "request_air_ticket"
                            },
                            {"type": "date", "label": t["departure_date"], "name": "departure_date", "conditional": "request_air_ticket"},
                            {"type": "date", "label": t["return_date"], "name": "return_date", "conditional": "request_air_ticket and trip_type == '2'"},
                            {"type": "checkbox", "label": t["request_visa"], "name": "request_visa", "required": False},
                            {"type": "date", "label": t["visa_start"], "name": "visa_start", "conditional": "request_visa"},
                            {"type": "date", "label": t["visa_end"], "name": "visa_end", "conditional": "request_visa"}
                        ],
                        "annualVacationRuleKSA": rule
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
                        t["rejoin_on"]: fmt(rj),
                        t["reason"]: state["reason"]
                    }
                    if state["documents"]:
                        # Show all uploaded filenames
                        details[t["document"]] = ", ".join(d["thumbnailId"] for d in state["documents"])

                    widget = {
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
                error_key = e.args[0]
                # Friendlier message that mentions both formats
                if error_key == "invalid_upload_segment":
                    error_msg = "Invalid upload segment. Send 'none', a single 'docId,ext,filename', or multiple 'docId|ext|filename;docId2|ext2|filename2'."
                else:
                    error_msg = t.get(error_key, "Please check your inputs and try again.")
                logger.error(f"ValueError in collect_reason_and_document: {error_key}")
                return error_with_restart(state, msgs + [AIMessage(content=error_msg)], t)
            except Exception as e:
                logger.error(f"Error in collect_reason_and_document: {e}", exc_info=True)
                return error_with_restart(
                    state,
                    msgs + [AIMessage(content=t.get("fallback_error", "Something went wrong. Please try again."))],
                    t
                )
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {t['reason_document_prompt']}")],
                "is_error": False
            }

        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
                parts = user_input.split(',', 2)
                if len(parts) < 3:
                    raise ValueError("invalid_reason_format")

                resump_in, reason, upload_part = parts
                resump_in = resump_in.strip()
                reason = reason.strip()
                upload_part = upload_part.strip()

                state["reason"] = reason

                if resump_in == "none":
                    end_dt = datetime.fromisoformat(state["end_date"])
                    rj_dt = end_dt + timedelta(days=1)
                else:
                    try:
                        rj_dt = datetime.strptime(resump_in, "%d %m %Y")
                    except ValueError:
                        raise ValueError("invalid_resumption_date")

                state["rejoining_date_iso"] = rj_dt.strftime("%Y-%m-%dT00:00:00.00")

                if upload_part == "none":
                    state["documents"] = []
                else:
                    doc_parts = upload_part.split(',')
                    if len(doc_parts) != 3:
                        raise ValueError("invalid_upload_segment")
                    doc_id, doc_type, thumbnail_id = [p.strip() for p in doc_parts]
                    state["documents"] = [{
                        "documentId": doc_id,
                        "documentType": doc_type,
                        "thumbnailId": thumbnail_id
                    }]

                sd = datetime.fromisoformat(state["start_date"])
                ed = datetime.fromisoformat(state["end_date"])
                ad = datetime.now()
                rj = rj_dt

                def fmt(d):
                    return d.strftime("%d %m %Y")

                if state["selected_leave_type"]["leaveTypeName"]["en"]["name"].lower() == "annual leave":
                    restrictions_obj = (state.get("restriction_data") or {}).get("employeeLeaveRestrictions") or {}
                    rule_from_server = restrictions_obj.get("annualVacationRuleKSA")
                    rule = rule_from_server if rule_from_server is not None else state.get("client_annualVacationRuleKSA")

                    widget = {
                        "type": "form",
                        "title": t["annual_leave_details_title"],
                        "fields": [
                            {
                                "type": "checkbox",
                                "label": t["request_advanced_pay"],
                                "name": "request_advanced_pay",
                                "required": state["applied_days"] >= 5,
                                "value": f"{datetime.fromisoformat(state['start_date']).strftime('%d %m %Y')} - {datetime.fromisoformat(state['end_date']).strftime('%d %m %Y')}",
                                "note": t["advanced_pay_note"] if state["applied_days"] >= 5 else None
                            },
                            {"type": "date", "label": t["advanced_pay_start"], "name": "advanced_pay_start", "conditional": "request_advanced_pay"},
                            {"type": "date", "label": t["advanced_pay_end"], "name": "advanced_pay_end", "conditional": "request_advanced_pay"},
                            {"type": "checkbox", "label": t["request_air_ticket"], "name": "request_air_ticket", "required": False},
                            {
                                "type": "dropdown",
                                "label": t["trip_type"],
                                "name": "trip_type",
                                "options": [{"label": t["one_way"], "value": "1"}, {"label": t["round_trip"], "value": "2"}],
                                "conditional": "request_air_ticket"
                            },
                            {"type": "date", "label": t["departure_date"], "name": "departure_date", "conditional": "request_air_ticket"},
                            {"type": "date", "label": t["return_date"], "name": "return_date", "conditional": "request_air_ticket and trip_type == '2'"},
                            {"type": "checkbox", "label": t["request_visa"], "name": "request_visa", "required": False},
                            {"type": "date", "label": t["visa_start"], "name": "visa_start", "conditional": "request_visa"},
                            {"type": "date", "label": t["visa_end"], "name": "visa_end", "conditional": "request_visa"}
                        ],
                        "annualVacationRuleKSA": rule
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
                        t["rejoin_on"]: fmt(rj),
                        t["reason"]: state["reason"]
                    }
                    if state["documents"]:
                        details[t["document"]] = state["documents"][0]["thumbnailId"]

                    widget = {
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
                error_key = e.args[0]
                error_msg = t.get(error_key, "Please check your inputs and try again.")
                logger.error(f"ValueError in collect_reason_and_document: {error_key}")
                return error_with_restart(state, msgs + [AIMessage(content=error_msg)], t)
            except Exception as e:
                logger.error(f"Error in collect_reason_and_document: {e}", exc_info=True)
                return error_with_restart(
                    state,
                    msgs + [AIMessage(content=t.get("fallback_error", "Something went wrong. Please try again."))],
                    t
                )
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {t['reason_document_prompt']}")],
                "is_error": False
            }

    ### STEP: COLLECT ANNUAL LEAVE DETAILS
    if step == "collect_annual_leave_details":
        classification = classify_input(step, user_input, state)
        if classification == "expected":
            try:
                form_data = json.loads(raw_input)
                state["annual_leave_details"] = form_data

                annual_details = form_data.get("annualVacationDetailsKSA", {})
                is_adv_pay = annual_details.get("isAdvancePayRequested", False)
                is_ticket = annual_details.get("isAirTicketRequested", False)
                is_visa = annual_details.get("isVisaRequested", False)

                advance_pay = form_data.get("advancePay", {}) if is_adv_pay else {}
                ticket_request = form_data.get("ticketRequest", {}) if is_ticket else {}
                visa_request = form_data.get("visaRequest", {}) if is_visa else {}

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
                    trip_type = t.get("round_trip", "Round Trip") if trip_type_code == "2" else t.get("one_way", "One Way")
                    main_details[t.get("air_ticket", "Air Ticket")] = trip_type
                if is_visa:
                    visa_type = t.get("Multi Exit Re-Entry", "Multi Exit Re-Entry") if visa_request.get("employeeVisaDetails", {}).get("isMultiExitReEntry") else t.get("Single Entry", "Single Entry")
                    main_details[t.get("visa", "Visa")] = visa_type

                card_structure = {
                    "type": "card",
                    "title": t["leave_details"],
                    "details": main_details
                }

                if is_adv_pay and advance_pay:
                    adv_pay_details = {
                        t.get("advanced_pay_start", "Advanced Pay Start Date"): fmt_detailed(advance_pay.get("startDate")),
                        t.get("advanced_pay_end", "Advanced Pay End Date"): fmt_detailed(advance_pay.get("endDate"))
                    }
                    card_structure[t.get("advanced_pay", "Advanced Pay")] = adv_pay_details

                if is_ticket and ticket_request:
                    emp_ticket = ticket_request.get("employeeTicket", {})
                    trip_type_code = emp_ticket.get("tripType", "1")
                    trip_type_label = t.get("round_trip", "Round Trip") if trip_type_code == "2" else t.get("one_way", "One Way")

                    air_ticket_details = { t.get("trip_type", "Trip Type"): trip_type_label }
                    if trip_type_code == "2":
                        trip_details = emp_ticket.get("roundTrip", {})
                    else:
                        trip_details = emp_ticket.get("oneWayTrip", {})

                    if trip_details:
                        air_ticket_details[t.get("departure_date", "Departure Date")] = fmt_detailed(trip_details.get("departureDate"))
                        if trip_type_code == "2":
                            air_ticket_details[t.get("return_date", "Return Date")] = fmt_detailed(trip_details.get("returnDate"))
                        air_ticket_details[t.get("departure_station", "Departure Station")] = trip_details.get("origin", "")
                        air_ticket_details[t.get("arrival_station", "Arrival Station")] = trip_details.get("destination", "")

                    dependents = ticket_request.get("dependentInformations", [])
                    if dependents:
                        air_ticket_details[t.get("dependents", "Dependents")] = f"{len(dependents)} dependent(s) included"

                    card_structure[t.get("air_ticket", "Air Ticket")] = air_ticket_details

                if is_visa and visa_request:
                    emp_visa = visa_request.get("employeeVisaDetails", {})
                    visa_dates = emp_visa.get("visaDates", {})
                    is_multi = emp_visa.get("isMultiExitReEntry", False)
                    visa_type_label = t.get("Multi Exit Re-Entry", "Multi Exit Re-Entry") if is_multi else t.get("Single Entry", "Single Entry")

                    visa_details = {
                        t.get("visa_type", "Visa Type"): visa_type_label,
                        t.get("exit_date", "Exit Date"): fmt_detailed(visa_dates.get("startDate")),
                        t.get("entry_date", "Entry Date"): fmt_detailed(visa_dates.get("endDate")),
                    }

                    dependents = visa_request.get("dependentInformations", [])
                    if dependents:
                        visa_details[t.get("dependents", "Dependents")] = f"{len(dependents)} dependent(s) included"

                    card_structure[t.get("visa", "Visa")] = visa_details

                widget = {
                    "card": card_structure,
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
                return error_with_restart(
                    state,
                    msgs + [AIMessage(content=t.get("error_processing_annual_details", "We couldn’t process the special requests. Please try again."))],
                    t
                )
        elif classification == "question":
            answer = handle_question(step, user_input, state)
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {t['annual_leave_details_prompt']}")],
                "is_error": False
            }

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
                            "dayLeaveDetails": [
                                {
                                    "date": (sd + timedelta(days=i)).strftime("%Y-%m-%dT00:00:00"),
                                    "dayType": 1,
                                    "daySessionDetails": {"daySessionType": 2},
                                    "isConsideredLeave": True
                                }
                                for i in range((ed - sd).days + 1)
                            ]
                        },
                        "documents": state.get("documents", []),
                        "applicationDate": ad.strftime("%Y-%m-%dT00:00:00.00"),
                        "rejoiningDate": state["rejoining_date_iso"]
                    }

                    if state["selected_leave_type"]["leaveTypeName"]["en"]["name"].lower() == "annual leave":
                        record_type = "annualLeaveRecord"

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
                                    if "ticketDetails" in dependent:
                                        ticket_details = dependent["ticketDetails"]
                                        if ticket_details.get("oneWayTrip"):
                                            one_way = ticket_details["oneWayTrip"]
                                            if "origin" in one_way and "destination" in one_way:
                                                one_way["departure"] = one_way.pop("origin")
                                                one_way["arrival"] = one_way.pop("destination")

                        payload = {
                            **base_payload,
                            "annualVacationDetailsKSA": {
                                "isAdvancePayRequested": ksa_details.get("isAdvancePayRequested", False),
                                "isAirTicketRequested": ksa_details.get("isAirTicketRequested", False),
                                "isVisaRequested": ksa_details.get("isVisaRequested", False)
                            },
                            "advancePay": annual_details_from_state.get("advancePay") if ksa_details.get("isAdvancePayRequested") else None,
                            "ticketRequest": corrected_ticket_request,
                            "visaRequest": annual_details_from_state.get("visaRequest")
                        }
                    else:
                        record_type = "grantLeaveRecord"
                        payload = base_payload

                    status, result = submit_leave_application(
                        company_id, employee_id,
                        state["selected_leave_type"]["employeeLeaveTypeId"],
                        record_type,
                        payload,
                        LEAVE_API_TOKEN
                    )
                    if status >= 400:
                        err = result.get("error", {})
                        code = err.get("code", "")
                        msg = t.get(code, t.get("error_submitting", "Your request couldn’t be submitted. Please try again."))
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
                    return {
                        **state,
                        "messages": msgs + [AIMessage(content=t["await_approval"])],
                        "widget": widget,
                        "current_step": "complete",
                        "is_error": False
                    }
                except Exception as e:
                    logger.error(f"Error submitting leave: {e}", exc_info=True)
                    return error_with_restart(
                        state,
                        msgs + [AIMessage(content=str(e) or t.get("fallback_error", "Something went wrong. Please try again."))],
                        t
                    )
            elif any(word in user_input.lower() for word in no_responses):
                widget = {
                    "type": "card",
                    "title": t["canceled_title"],
                    "details": {"Message": t["canceled_message"]}
                }
                return {
                    **state,
                    "messages": msgs + [AIMessage(content=t["leave_aborted"])],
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
            answer = handle_question(step, user_input, state)
            return {
                **state,
                "messages": msgs + [AIMessage(content=f"{answer} {t['confirm_prompt']}")],
                "is_error": False
            }

    ### FALLBACK (catch-all)
    return error_with_restart(
        state,
        msgs + [AIMessage(content=t.get("fallback_error", "Something went wrong. Please try again."))],
        t
    )
    
def leave_human(state: State, config) -> State:
    """Handle human input interruption."""
    user_text = interrupt(value="user")
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=user_text)],
        "is_error": state.get("is_error", False)
    }

def leave_complete(state: State) -> State:
    """Complete the leave application process."""
    language = state.get("language", "en")
    translations_arr  = translations.get(language, translations["en"])
    t = {**translations_arr["leave"], **translations_arr["common"]}
    last = state["messages"][-1].content if state["messages"] else ""
    if state.get("is_error", False) or t["submitted_title"].lower() in last.lower():
        return {
            **state,
            "action": None,
            "current_step": None,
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