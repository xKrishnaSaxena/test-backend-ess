import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

def extract_task_data(
    api_response: Dict[str, Any],
    lang: str,
    translations_map: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract task data including all approvers."""
    translations_arr = translations_map.get(lang, translations_map["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    status_translations = t.get(
        "status_translations",
        translations_map["en"].get("status_translations", {})
    )
    if not status_translations:
        logger.warning(f"No status translations for '{lang}' or 'en'")

    def get_localized_value(obj: dict, path: str, fallback_lang: str = "en") -> str:
        try:
            keys = path.split('.')
            current = obj
            for key in keys:
                if key == '[lang]':
                    current = current.get(lang, current.get(fallback_lang, {}))
                else:
                    current = current[key]
            return current
        except (KeyError, TypeError):
            return ""

    def map_status(status_code: Any) -> str:
        code_str = str(status_code)
        if code_str not in status_translations:
            logger.warning(f"Unknown status code: {code_str}")
        return status_translations.get(code_str, "Unknown")

    extracted: Dict[str, Any] = {}
    try:
        # — employee name & initials
        full_name = (
            get_localized_value(api_response, "employee.name.[lang].fullName")
            or get_localized_value(api_response, "employee.name.en.fullName")
        )
        if full_name:
            parts = full_name.split()[:2]
            extracted["initials"] = "".join(p[0].upper() for p in parts if p)
        extracted["full-name"] = full_name or ""

        # — code & designation
        emp = api_response.get("employee", {})
        emp_code = emp.get("employeeCode", "")
        desig = (
            get_localized_value(emp, "designation.name.[lang]")
            or get_localized_value(emp, "designation.name.en")
        )
        extracted["employee-code-designation"] = f"{emp_code} – {desig}"

        # — overall status
        overall = api_response.get("approvalStatus")
        current_step = next(
            (s["workflowTaskStatus"]
             for s in api_response.get("approvalTimeLines", [])
             if s.get("isCurrent")),
            None
        )
        extracted["overall-status"] = map_status(current_step if current_step is not None else overall)

        # — approvers
        approvers: List[Dict[str, Any]] = []
        for step in api_response.get("approvalTimeLines", []):
            approver = step.get("approver", {})
            if approver.get("isEmployee"):
                emp_obj = approver["employee"]
                name = (
                    get_localized_value(emp_obj, "name.[lang].fullName")
                    or get_localized_value(emp_obj, "name.en.fullName")
                )
                des = (
                    get_localized_value(emp_obj, "designation.name.[lang]")
                    or get_localized_value(emp_obj, "designation.name.en")
                )
            else:
                name, des = approver.get("loginName", "Unknown"), "N/A"

            approvers.append({
                "step": step.get("serialNo"),
                "name": name,
                "designation": des,
                "status": map_status(step.get("workflowTaskStatus")),
                "is_current": step.get("isCurrent", False),
                "is_final": step.get("isFinalApprover", False),
            })
        extracted["approvers"] = approvers

        # — task type
        task_name = (
            get_localized_value(api_response, "taskDefinition.taskName.[lang]")
            or get_localized_value(api_response, "taskDefinition.taskName.en")
        )
        extracted["type"] = task_name

        # — multi‑fields
        multi = api_response.get("moduleData", {}).get("taskDetailsMulti", {})
        def pick(field: str) -> str:
            node = multi.get(field, {})
            return node.get(lang) or node.get("en") or ""

        extracted.update({
            "leave-type": pick("Leave Type"),
            "pay-type": pick("Pay Type"),
            "leave-period": pick("Leave Period"),
            "total-duration": pick("Total Duration"),
            "resumption-date": pick("Resumption Date"),
            "application-submitted": pick("Application Submission Date"),
            "reason": pick("Reason"),
        })

        # — attachments
        docs: List[str] = []
        for key, node in multi.items():
            if key.lower().startswith("attachment") and key[len("attachment"):].isdigit():
                url = node.get(lang) or node.get("en") or ""
                if url:
                    docs.append(url.split("/")[-1])
        extracted["documents"] = ", ".join(docs) or t.get("no_documents", "")

        # — total stages
        extracted["total-approval-stages"] = api_response.get("totalApprovalStages", 0)

    except Exception as e:
        logger.error(f"Error extracting task data: {e}")

    return extracted
