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
    # path = f"/api/leave/companies/{company_id}/employees/{employee_id}/leavetypes?getDetails=true"
    # status, data = make_request("GET", path, {"Authorization": token, "Content-Type": "application/json"})
    # if status >= 400:
    #     raise HTTPException(status_code=status, detail=data)
    # return data

    # Hard-coded stub for Render deployment
    return [
        {
            "leaveTypeId": "3a1b292a-021b-d983-d7d2-2b9cef1a937a",
            "leaveTypeName": {
                "en": {"name": "Encashment Leave Type"},
                "ar": {"name": "نوع الإجازة النقدية"}
            },
            "leaveCode": "ENC",
            "employeeId": "00000000-0000-0000-0000-000000000000",
            "leaveColor": "#bd4444",
            "leaveIcon": "pi pi-align-center",
            "payType": 2,
            "payRulesOnLeavesTaken": None,
            "leaveEntitlementType": 1,
            "unitOfLeave": 1,
            "description": {
                "en": {"name": "Encashment Leave Type"},
                "ar": {"name": "نوع الإجازة النقدية"}
            },
            "validity": {
                "startDate": "2010-01-01T00:00:00Z",
                "endDate": "9999-12-31T23:59:59.9999999Z"
            },
            "applicableDateRange": {
                "startDate": "2020-07-01T00:00:00Z",
                "endDate": "9999-12-31T23:59:59.9999999Z"
            },
            "isActive": True,
            "isSystemDefault": False,
            "isCountrySpecific": False,
            "countryCode": None,
            "isCustomized": True,
            "isAccrualBalanceTracking": True,
            "employeeLeaveFixedEntitlements": [
                {
                    "id": "3a1b61b9-4a39-a07b-057e-b87395df6267",
                    "entitlementName": {
                        "en": {"name": "Encashment  Policy"},
                        "ar": {"name": "Encashment  Policy"}
                    },
                    "effectiveAfter": "2020-07-01T00:00:00Z",
                    "isEncashmentAllowed": False,
                    "accrual": {
                        "frequency": 4,
                        "accrualDetails": {
                            "oneTimeAccrual": None,
                            "weeklyAccrual": None,
                            "biWeeklyAccrual": None,
                            "monthlyAccrual": {
                                "accrualOn": 1,
                                "quantity": 1.5,
                                "addedTo": 1
                            },
                            "quarterlyAccrual": None,
                            "halfYearlyAccrual": None,
                            "yearlyAccrual": None
                        }
                    },
                    "isResetAllowed": False,
                    "reset": None,
                    "advanceOptions": {"openingBalance": 0, "maximumBalance": 0}
                }
            ],
            "employeeLeaveGrantEntitlements": [],
            "employeeLeaveRestrictions": {
                "id": "3a1b61b9-4a3b-8941-3074-47efcc79e5c7",
                "countDayAs": 2,
                "weekendAfterLeavePeriod": {"isCountedAsLeave": False, "countedAfter": 0},
                "holidaysAfterLeavePeriod": {"isCountedAsLeave": False, "countedAfter": 0},
                "holidayBetweenLeave": {"isCountedAsLeave": False, "countedAfter": 0},
                "weekendBetweenLeave": {"isCountedAsLeave": False, "countedAfter": 0},
                "exceedLeaveBalanceOption": {"isAllowed": False, "allowedOption": 0},
                "leaveDurationsAllowed": {
                    "isFullDayAllowed": True,
                    "isHalfDayAllowed": False,
                    "isQuarterDayAllowed": False,
                    "isHourlyAllowed": False
                },
                "annualVacationRuleKSA": {
                    "allowAdvancePay": False,
                    "minimumAllowed": {"isAllowed": False, "limit": 0},
                    "maximumAllowed": {"isAllowed": False, "limit": 0},
                    "isAirTicketRequestAllowed": False,
                    "isVisaRequestAllowed": False
                },
                "pastDateRule": {"isAllowed": False, "limit": 0},
                "futureDateRules": {"isAllowed": False, "limit": 0, "leadTimeRequired": 0},
                "minimumLeavePerApplication": {"isAllowed": False, "limit": 0},
                "maximumLeavePerApplication": {"isAllowed": False, "limit": 0},
                "minimumGapBetweenTwoApplication": {"isAllowed": False, "limit": 0},
                "maximumApplicationAllowed": {"period": 0, "quantity": 0},
                "isRestrictedAppliedOn": False,
                "leaveCanOnlyBeAppliedOn": [],
                "isRestrictedCannotTakeWith": False,
                "leaveCannotBeTakenWith": [],
                "isRejoiningConfirmationRequired": True,
                "uploadFileIfLeaveExceeds": {"isAllowed": False, "limit": 0}
            },
            "isDeleted": False,
            "deleterId": None,
            "deletionTime": None,
            "lastModificationTime": None,
            "lastModifierId": None,
            "creationTime": "0001-01-01T00:00:00",
            "creatorId": None,
            "id": "3a1b61b9-4a3b-e25a-5baf-657e36d7f178"
        },
        {
            "leaveTypeId": "3a1b292b-9e10-1b58-98e7-4b2d89a5c119",
            "leaveTypeName": {
                "en": {"name": "UnPaid Leave"},
                "ar": {"name": "إجازة غير مدفوعة الأجر"}
            },
            "leaveCode": "UNP",
            "employeeId": "00000000-0000-0000-0000-000000000000",
            "leaveColor": "#1b4882",
            "leaveIcon": "pi pi-align-left",
            "payType": 1,
            "payRulesOnLeavesTaken": None,
            "leaveEntitlementType": 2,
            "unitOfLeave": 1,
            "description": {
                "en": {"name": "UnPaid Leave"},
                "ar": {"name": "إجازة غير مدفوعة الأجر"}
            },
            "validity": {
                "startDate": "2010-01-01T00:00:00Z",
                "endDate": "9999-12-31T23:59:59.9999999Z"
            },
            "applicableDateRange": {
                "startDate": "2020-07-01T00:00:00Z",
                "endDate": "9999-12-31T23:59:59.9999999Z"
            },
            "isActive": True,
            "isSystemDefault": False,
            "isCountrySpecific": False,
            "countryCode": None,
            "isCustomized": True,
            "isAccrualBalanceTracking": True,
            "employeeLeaveFixedEntitlements": [],
            "employeeLeaveGrantEntitlements": [
                {
                    "effectiveAfter": "2020-07-01T00:00:00Z",
                    "isGrantCreditRequired": False,
                    "isLimitedOnFrequency": True,
                    "grantFrequencyLimit": {"limit": 30, "period": 2},
                    "grantCreditRestriction": None,
                    "isResetAllowed": False,
                    "reset": None,
                    "advanceOptions": None
                }
            ],
            "employeeLeaveRestrictions": {
                "id": "3a1b61b9-4a4a-f4be-d1ae-54a2e014808f",
                "countDayAs": 2,
                "weekendAfterLeavePeriod": {"isCountedAsLeave": False, "countedAfter": 0},
                "holidaysAfterLeavePeriod": {"isCountedAsLeave": False, "countedAfter": 0},
                "holidayBetweenLeave": {"isCountedAsLeave": False, "countedAfter": 0},
                "weekendBetweenLeave": {"isCountedAsLeave": False, "countedAfter": 0},
                "exceedLeaveBalanceOption": {"isAllowed": False, "allowedOption": 0},
                "leaveDurationsAllowed": {
                    "isFullDayAllowed": True,
                    "isHalfDayAllowed": False,
                    "isQuarterDayAllowed": False,
                    "isHourlyAllowed": False
                },
                "annualVacationRuleKSA": {
                    "allowAdvancePay": False,
                    "minimumAllowed": {"isAllowed": False, "limit": 0},
                    "maximumAllowed": {"isAllowed": False, "limit": 0},
                    "isAirTicketRequestAllowed": False,
                    "isVisaRequestAllowed": False
                },
                "pastDateRule": {"isAllowed": False, "limit": 0},
                "futureDateRules": {"isAllowed": False, "limit": 0, "leadTimeRequired": 0},
                "minimumLeavePerApplication": {"isAllowed": False, "limit": 0},
                "maximumLeavePerApplication": {"isAllowed": False, "limit": 0},
                "minimumGapBetweenTwoApplication": {"isAllowed": False, "limit": 0},
                "maximumApplicationAllowed": {"period": 0, "quantity": 0},
                "isRestrictedAppliedOn": False,
                "leaveCanOnlyBeAppliedOn": [],
                "isRestrictedCannotTakeWith": False,
                "leaveCannotBeTakenWith": [],
                "isRejoiningConfirmationRequired": True,
                "uploadFileIfLeaveExceeds": {"isAllowed": False, "limit": 0}
            },
            "isDeleted": False,
            "deleterId": None,
            "deletionTime": None,
            "lastModificationTime": None,
            "lastModifierId": None,
            "creationTime": "0001-01-01T00:00:00",
            "creatorId": None,
            "id": "3a1b61b9-4a4a-760b-54ca-74204021b1c1"
        }
    ]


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

def submit_leave_application(company_id, employee_id, leave_type_id, record_type, payload, token):
    """Submit the leave application with dynamic record type."""
    path = f"/api/leave/companies/{company_id}/employees/{employee_id}/leaveTypes/{leave_type_id}/{record_type}?processingMode=2"
    status, data = make_request("POST", path, {"Authorization": token, "Content-Type": "application/json"}, json.dumps(payload))
    return status, data