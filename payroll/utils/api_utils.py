import json
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import Optional
from langsmith import traceable
from config.logging_config import logger
from functools import lru_cache
from config.translations_config import load_translations

translations=load_translations()
_payroll_client = httpx.Client(timeout=5.0)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.5, max=4))
def make_request(method: str, url: str, headers: dict, body: Optional[str] = None):
    try:
        logger.info(f"Sending API request: {method} {url}")
        json_body = json.loads(body) if body and isinstance(body, str) else body
        resp = _payroll_client.request(method, url, headers=headers, json=json_body)
        logger.info(f"API response status: {resp.status_code}")
        return resp
    except httpx.RequestError as e:
        logger.error(f"API request error: {e}")
        raise

@traceable
@lru_cache(maxsize=128)
def fetch_employee_payroll_data(company_id: str, employee_id: str, start_date: str, end_date: str,token:str,language: str = "en") -> dict:
    logger.info(f"Fetching payroll data for company_id: {company_id}, employee_id: {employee_id}, period: {start_date} to {end_date}")
    headers = {'Authorization': f'Bearer {token}'}
    url = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/companies/{company_id}/Employees/{employee_id}/Payrolls/?payrollStartDate={start_date}&payrollEndDate={end_date}"
    logger.info(f"Requesting API URL: {url}")
    
    def get_nested(data, keys, default='N/A'):
        current = data
        for key in keys:
            if current is None or (isinstance(current, dict) and key not in current):
                return default
            current = current.get(key) if isinstance(current, dict) else current
        return current if current is not None else default

    try:
        res = make_request("GET", url, headers)
        response_body = res.text
        logger.info(f"API Response Status: {res.status_code}, Body: {response_body[:100]}...")
        
        if res.status_code == 200:
            res_data = json.loads(response_body) if response_body else []
            if not res_data:
                logger.warning("API returned 200 but no data.")
                return {"error": "No payroll data found for this period"}
            
            if isinstance(res_data, list):
                if len(res_data) == 0:
                    logger.warning("API returned an empty list.")
                    return {"error": "No payroll data found for this period"}
                data = res_data[0]
                logger.info(f"Using first payroll entry from list: {data.get('id')}")
            else:
                data = res_data
                
            earnings = data.get('earnings', [])
            housing = 0
            travel = 0
            for earning in earnings:
                name = get_nested(earning, ['earning', 'name', language, 'name'], default='Earning').lower()
                amount = earning.get('netPeyableAmount', 0)
                if "housing" in name:
                    housing += amount
                elif "travel" in name or "transport" in name:  
                    travel += amount

            payroll_data = {
                "employee_name": get_nested(data, ['employeeName', language, 'fullName']),
                "employee_code": data.get('employeeCode', 'N/A'),
                "designation": get_nested(data, ['designation', 'names', language, 'name']),
                "date_of_joining": data.get('dateOfJoining', 'N/A'),
                "payroll_cycle": get_nested(data, ['payrollSettings', 'monthlyDetails', 'payrollCycle']),
                "payment_date": get_nested(data, ['payrollSettings', 'monthlyDetails', 'paymentReleaseDate']),
                "attendance_period": f"{get_nested(data, ['payrollSettings', 'monthlyDetails', 'attendancePeriod', 'startDate'])} to {get_nested(data, ['payrollSettings', 'monthlyDetails', 'attendancePeriod', 'endDate'])}",
                "days_worked": data.get('paySummaryData', {}).get('daysWorked', 0),
                "absent_days": data.get('paySummaryData', {}).get('absent', 0),
                "currency": get_nested(data, ['payCurrency', 'currencySymbol'], default='SAR'),
                "earnings": [
                    {
                        "name": get_nested(e, ['earning', 'name', language, 'name'], default=('Earning' if language=="en" else "بدل")),
                        "amount": e.get('netPeyableAmount', 0)
                    }
                    for e in earnings
                ],
                "deductions": [
                    {
                        "name": get_nested(d, ['deduction', 'name', language, 'name'], default=('Deduction' if language=="en" else "خصم")),
                        "amount": d.get('deductionAmount', 0)
                    }
                    for d in data.get('deductions', [])
                ],
                "total_earnings": data.get('paySummaryData', {}).get('grossPayAmount', 0),
                "total_deductions": data.get('paySummaryData', {}).get('totalDeductions', 0),
                "net_pay": data.get('paySummaryData', {}).get('netAmountPayable', 0),
                "housing": housing,
                "travel": travel
            }
            logger.info(f"API call successful for company_id: {company_id}, employee_id: {employee_id}, period: {start_date} to {end_date}")
            return payroll_data
        else:
            logger.error(f"API returned non-200 status: {res.status_code}, Reason: {res.reason}, Body: {response_body}")
            return {"error": f"API error: Status {res.status_code}, Reason: {res.reason}"}
    except json.JSONDecodeError as je:
        logger.error(f"JSON decode error: {je}, Response: {response_body}")
        return {"error": "Invalid response format from payroll API"}
    except Exception as e:
        logger.error(f"Error fetching employee payroll: {e}")
        return {"error": f"Unable to retrieve employee payroll data: {str(e)}"}
    
@traceable
def get_salary_structure(
    employee_id: str,
    start_date_str: str,
    end_date_str: str,
    auth_token: str,
    language: str = "en"
) -> dict:
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }
    headers = {'Authorization': f'Bearer {auth_token}'}
    url = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/employees/paymap?employeeId={employee_id}&includeDetails=true"
    logger.info(f"Requesting API URL: {url}")

    def get_nested(data, keys, default='N/A'):
        current = data
        for key in keys:
            if current is None or (isinstance(current, dict) and key not in current):
                return default
            current = current.get(key) if isinstance(current, dict) else current
        return current if current is not None else default

    try:
        res = make_request("GET", url, headers)
        response_body = res.text
        logger.info(f"API Response Status: {res.status_code}, Body: {response_body[:100]}...")
        
        if res.status_code == 200:
            res_data = json.loads(response_body) if response_body else {}
            if not res_data:
                logger.warning("API returned 200 but no data.")
                return {"error": t["no_data_error"]}
            
            if isinstance(res_data, list):
                if len(res_data) == 0:
                    logger.warning("API returned an empty list.")
                    return {"error": t["no_data_error"]}
                data = res_data[0]
            else:
                data = res_data
    
            selected_paymap = None
            for paymap in data.get('payMaps', []):
                pm_start = paymap['startDate']
                pm_end = paymap['endDate']
                if (start_date_str <= pm_end) and (end_date_str >= pm_start):
                    selected_paymap = paymap
                    break
        
            if not selected_paymap:
                raise ValueError(t["no_salary_structure_error"])
        
            def process_components(components, exclude_shortcodes, component_type):
                filtered = []
                for component in components:
                    short_code = get_nested(component, ['type', 'shortCode'], '').upper()
                    if short_code in exclude_shortcodes:
                        continue
                    calc_type = get_nested(component, ['amountCalculation', 'calculationType'], 1)
                    calculation = ""
                    if calc_type == 1:
                        amount = component.get('amount', 0)
                        calculation = t["calculation_flat"].format(amount=amount)
                    elif calc_type == 2:
                        percentage = get_nested(component, ['amountCalculation', 'percentage'], 0)
                        calculation = t["calculation_percentage"].format(percentage=percentage)
                    elif calc_type == 3:
                        formula = component.get('amountCalculation', {}).get('formula', [])
                        formula_parts = []
                        for item in formula:
                            item_percent = item.get('percentage', 0)
                            item_type = get_nested(item, ['typeName', language, 'name'], t["base_label"])
                            formula_parts.append(t["calculation_formula_part"].format(percentage=item_percent, type_name=item_type))
                        calculation = " + ".join(formula_parts)
                    else:
                        calculation = t["calculation_na"]
                    filtered_component = {
                        'name': get_nested(component, ['name', language, 'name'], t[f"{component_type.lower()}_label"]),
                        'monthly': component.get('amount', 0),
                        'annual': component.get('annualAmount', component.get('amount', 0) * 12),
                        'calculation': calculation,
                        'type': get_nested(component, ['type', 'name', language, 'name'], t[f"{component_type.lower()}_label"]),
                        'is_included_in_salary_structure': component.get('isPartOfSalaryStructure', False),
                        'short_code': short_code
                    }
                    filtered.append(filtered_component)
                return filtered
        
            earnings = process_components(selected_paymap['earnings'], {'ECASH', 'OVERT'}, 'Earning')
            deductions = process_components(selected_paymap['deductions'], {'LOPAY'}, 'Deduction')
        
            basic = next((comp for comp in earnings if comp['short_code'] == 'BASIC'), None)
            allowances = [comp for comp in earnings if comp != basic] if basic else earnings.copy()

            reimbursements = []
            for r in selected_paymap.get('reimbursements', []):
                reimbursements.append({
                    'name': get_nested(r, ['name', language, 'name'], t["reimbursement_label"]),
                    'monthly': r.get('grantAmount', 0),
                    'annual': r.get('annualGrantAmount', r.get('grantAmount', 0) * 12)
                })

            social_insurances = []
            for insurance in selected_paymap.get('socialInsurances', []):
                calculated_on = []
                for item in insurance.get('subscriptionFormula', []):
                    calculated_on.append(get_nested(item, ['earningTypeName', language, 'name'], t["base_label"]))
                social_insurances.append({
                    'name': get_nested(insurance, ['name', language, 'name'], t["social_insurance_label"]),
                    'employee_contribution': f"{insurance.get('employeeContribution', 0)}%",
                    'employer_contribution': f"{insurance.get('employerContribution', 0)}%",
                    'calculated_on': calculated_on
                })

            salary_structure = {
                'basic': {
                    'name': basic['name'],
                    'monthly': basic['monthly'],
                    'annual': basic['annual'],
                    'calculation': basic['calculation']
                } if basic else None,
                'allowances': allowances,
                'reimbursements': reimbursements,
                'deductions': deductions,
                'social_insurances': social_insurances,
                'total_ctc': {
                    'monthly': selected_paymap['employeeMonthlyCTC'],
                    'annual': selected_paymap['employeeAnnualCTC']
                }
            }

            logger.info(f"Successfully fetched salary structure for employee_id: {employee_id}")
            return salary_structure
    except json.JSONDecodeError as je:
        logger.error(f"JSON decode error: {je}, Response: {response_body}")
        return {"error": t["json_decode_error"]}
    except Exception as e:
        logger.error(f"Error fetching employee salary structure: {e}")
        return {"error": str(e)}
    