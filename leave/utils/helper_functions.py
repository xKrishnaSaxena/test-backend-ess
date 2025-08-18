from datetime import datetime
from config.translations_config import load_translations

translations=load_translations()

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

def extract_json_from_response(response):
    """Extract JSON from LLM response."""
    start = response.find("```json")
    if start == -1:
        return None
    start += len("```json")
    end = response.find("```", start)
    if end == -1:
        return None
    json_str = response[start:end].strip()
    return json_str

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