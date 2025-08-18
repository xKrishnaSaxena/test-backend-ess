from typing import Dict, Any
import logging
from datetime import datetime
from config.translations_config import load_translations

translations=load_translations()

logger = logging.getLogger(__name__)

def format_calendar(entries, t):
    """Format calendar entries with translated durations."""
    out, applied = [], 0
    for e in entries:
        d = datetime.fromisoformat(e["date"])
        if e["isConsideredLeave"]:
            applied += 1
        duration = t["weekend"] if e["dayType"] == 2 else t["full_day"]
        out.append({
            "leaveDate": d.strftime("%d %b %Y"),
            "duration": duration
        })
    out.append({"leaveDate": "Total", "duration": f"{applied} {t['days']}"})
    return out

def map_leave_types(data, language):
    """Map leave types from API response to a simplified structure."""
    def get_pay_type(pay_type):
        return "Paid" if pay_type == 2 else "Unpaid" if pay_type == 1 else "Unknown"

    mapped_leaves = []
    for leave in [l for l in data if l.get("isActive")]:
        leave_dict = {
            "leave_type_name": leave["leaveTypeName"][language]["name"],
            "pay_type": get_pay_type(leave.get("payType", 0)),
            "isActive": leave["isActive"]
        }
        mapped_leaves.append(leave_dict)
    return mapped_leaves

def fetch_data(key, state, param=None):
    """Fetch specific data for question handling."""
    language = state.get("language", "en")
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    if key == "leave_types":
        return ", ".join(lt["name"] for lt in state.get("available_leave_types", []))
    elif key == "balance":
        if param:
            for lt in state.get("available_leave_types", []):
                if lt["name"].lower() == param.lower():
                    return str(lt["grantLimit"])
        return t["balance_unavailable"]
    elif key == "upload_rule_days":
        restrictions = state.get("restriction_data", {}).get("employeeLeaveRestrictions", {})
        upload_rule = restrictions.get("uploadFileIfLeaveExceeds", {})
        if upload_rule.get("isAllowed", False):
            return str(upload_rule.get("days", t["unknown"]))
        else:
            return t["no_specific_requirement"]
    return t["error_processing_question"]



def extract_task_data(
    api_response: Dict[str, Any],
    translations: Dict[str, Dict[str, Any]],
    lang: str = "en"
) -> Dict[str, Any]:
    """
    Extract task data including all approvers and additional fields for dynamic approval logic,
    using the provided translations map.
    """
    translations_arr = translations.get(lang, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    status_translations = t.get("status_translations", {})

    def get_localized_value(obj: Dict[str, Any], path: str, fallback_lang: str = "en") -> str:
        try:
            current = obj
            for key in path.split('.'):
                if key == '[lang]':
                    current = current.get(lang, current.get(fallback_lang, {}))
                else:
                    current = current[key]
            return current or ""
        except Exception:
            return ""

    def get_task_details_multi_value(multi: Dict[str, Any], key: str) -> str:
        try:
            val = multi.get(key, {})
            return val.get(lang) or val.get("en") or ""
        except Exception:
            return ""

    def map_status(code: Any) -> str:
        return status_translations.get(str(code), "Unknown")

    extracted_data: Dict[str, Any] = {}
    try:
        # — Full name & initials —
        full_name = get_localized_value(api_response, "employee.name.[lang].fullName")
        if not full_name:
            full_name = get_localized_value(api_response, "employee.name.en.fullName")
        if full_name:
            parts = full_name.split()[:2]
            initials = "".join(p[0].upper() for p in parts if p)
            extracted_data["initials"] = initials
        extracted_data["full-name"] = full_name

        # — Employee code & designation —
        emp_code = api_response.get("employee", {}).get("employeeCode", "")
        designation = get_localized_value(api_response, "employee.designation.names.[lang].name")
        if not designation:
            designation = get_localized_value(api_response, "employee.designation.names.en.name")
        extracted_data["employee-code-designation"] = f"{emp_code} – {designation}"

        # — Overall status —
        overall_code = api_response.get("approvalStatus")
        current_status = None
        for step in api_response.get("approvalTimeLines", []):
            if step.get("isCurrent"):
                current_status = step.get("workflowTaskStatus")
                break
        status_code = current_status if current_status is not None else overall_code
        extracted_data["overall-status"] = map_status(status_code)

        # — Approvers list —
        approvers = []
        for step in api_response.get("approvalTimeLines", []):
            approver = step.get("approver", {})
            if approver.get("isEmployee"):
                emp = approver.get("employee", {})
                name = (
                    get_localized_value(emp, "name.[lang].fullName")
                    or get_localized_value(emp, "name.en.fullName")
                )
                desig = (
                    get_localized_value(emp, "designation.names.[lang].name")
                    or get_localized_value(emp, "designation.names.en.name")
                )
            else:
                name, desig = approver.get("userName", "Unknown"), "N/A"

            code = step.get("workflowTaskStatus")
            approvers.append({
                "step": step.get("serialNo"),
                "name": name,
                "designation": desig,
                "status": map_status(code),
                "is_current": step.get("isCurrent", False),
                "is_final": step.get("isFinalApprover", False)
            })
        extracted_data["approvers"] = approvers

        # — Task type —
        task_type = (
            get_localized_value(api_response, "taskDefinition.taskName.[lang]")
            or get_localized_value(api_response, "taskDefinition.taskName.en")
        )
        extracted_data["type"] = task_type

        # — Multi‐value details —
        multi = api_response.get("moduleData", {}).get("taskDetailsMulti", {})
        extracted_data["leave-type"]            = get_task_details_multi_value(multi, "Leave Type")
        extracted_data["pay-type"]              = get_task_details_multi_value(multi, "Pay Type")
        extracted_data["leave-period"]          = get_task_details_multi_value(multi, "Leave Period")
        extracted_data["total-duration"]        = get_task_details_multi_value(multi, "Total Duration")
        extracted_data["resumption-date"]       = get_task_details_multi_value(multi, "Resumption Date")
        extracted_data["application-submitted"] = get_task_details_multi_value(multi, "Application Submission Date")
        extracted_data["reason"]                = get_task_details_multi_value(multi, "Reason")
        extracted_data["applicationFormId"]     = api_response.get("applicationFormId")

        # — Attachments —
        files = []
        for key, val in multi.items():
            if key.startswith("Attachment") and key[10:].isdigit():
                url = val.get(lang) or val.get("en")
                if url:
                    files.append(url.split("/")[-1])
        extracted_data["documents"] = ", ".join(files) or t.get("no_documents", "")

        # — Other metadata —
        extracted_data["total-approval-stages"] = api_response.get("totalApprovalStages", 0)
        extracted_data["createdBy"]             = api_response.get("createdBy", {})
        extracted_data["pendingAt"]             = api_response.get("pendingAt", {})
        extracted_data["approvalTimeLines"]     = api_response.get("approvalTimeLines", [])

    except Exception as e:
        logger.error(f"Error extracting task data: {e}", exc_info=True)

    return extracted_data
    