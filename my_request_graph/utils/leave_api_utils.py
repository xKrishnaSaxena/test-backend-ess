import httpx
import json
from fastapi import HTTPException
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import Optional
from config.logging_config import logger
HOST = "leave8.dev.zoolwork.com"
 
_client = httpx.Client(
    base_url=f"https://{HOST}",
    timeout=5.0,
)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.5, max=4))
def make_request(method: str, path: str, headers: dict, body: Optional[str] = None):
    try:
        logger.info(f"Sending API request: {method} {path}")
        logger.debug(f"Request headers: {headers}")
        json_body = None
        if body:
            if isinstance(body, str):
                try:
                    json_body = json.loads(body)
                except json.JSONDecodeError:
                    json_body = body
            else:
                json_body = body

        resp = _client.request(method, path, headers=headers, json=json_body)
        status = resp.status_code
        text = resp.text
        logger.info(f"API response status: {status}")
        logger.debug(f"API response body: {text}")

        try:
            parsed_data = resp.json()
        except json.JSONDecodeError:
            logger.error(f"Failed to parse API response as JSON: {text}")
            parsed_data = {}

        return status, parsed_data

    except httpx.RequestError as e:
        logger.error(f"API request error: {e}")
        raise HTTPException(status_code=502, detail="Upstream service unavailable")
    
def fetch_leave_types(company_id, employee_id, token):
    """Fetch available leave types from the API."""
    path = f"/api/leave/companies/{company_id}/employees/{employee_id}/leavetypes?getDetails=true"
    status, data = make_request("GET", path, {"Authorization": token, "Content-Type": "application/json"})
    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data

def fetch_calendar(company_id, employee_id, leave_map_id, start_iso, end_iso, token):
    """Fetch calendar data for the leave period."""
    path = f"/api/leave/company/{company_id}/employee/{employee_id}/leaveMap/{leave_map_id}/HolidayAndWorkSchedule/{start_iso}/{end_iso}"
    status, data = make_request("GET", path, {"Authorization": token, "Content-Type": "application/json"})
    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data

def fetch_restriction(company_id, employee_id, leave_type_id, start_iso, end_iso, token):
    """Fetch leave restrictions."""
    path = f"/api/leave/company/{company_id}/employee/{employee_id}/leaveType/{leave_type_id}/restrictionApplicable?startDate={start_iso}&endDate={end_iso}"
    status, data = make_request("GET", path, {"Authorization": token, "Content-Type": "application/json"})
    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data

def submit_leave_application(
    company_id: str,
    employee_id: str,
    leave_type_id: str,
    application_id: str,
    payload: dict,
    token: str,
    is_annual: bool = False,           
):
    """
    Update leave application.
    If is_annual=True → use /leaveApplication/
    else            → use /grantLeaveRecord/
    """
    endpoint = "leaveApplication" if is_annual else "grantLeaveRecord"
    path = (
        f"/api/leave/companies/{company_id}"
        f"/employees/{employee_id}"
        f"/leaveTypes/{leave_type_id}"
        f"/{endpoint}/{application_id}"
        f"?processingMode=2"
    )
    status, data = make_request(
        "PUT",
        path,
        {"Authorization": token, "Content-Type": "application/json"},
        json.dumps(payload)
    )
    return status, data



