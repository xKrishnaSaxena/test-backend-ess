import httpx
import json
from tenacity import retry, stop_after_attempt, wait_exponential
from config.logging_config import logger
from langsmith import traceable
from functools import lru_cache
from datetime import datetime
from typing import Optional
from config.translations_config import load_translations


translations=load_translations()

_client = httpx.Client(timeout=5.0)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.5, max=4))
def make_request(method: str, url: str, headers: dict, body: Optional[str] = None):
    try:
        logger.info(f"Sending API request: {method} {url}")
        json_body = json.loads(body) if body and isinstance(body, str) else body
        resp = _client.request(method, url, headers=headers, json=json_body)
        logger.info(f"API response status: {resp.status_code}")
        return resp
    except httpx.RequestError as e:
        logger.error(f"API request error: {e}")
        raise
######################################################################
########################API FUNCTIONS#################################
######################################################################
@traceable
def get_salary_structure(employee_id: str, start_date_str: str, end_date_str: str, auth_token: str, language: str = "en") -> dict:
    headers = {'Authorization': f'Bearer {auth_token}'}
    url = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/employees/paymap?employeeId={employee_id}&includeDetails=true"
    logger.info(f"Requesting API URL: {url}")

    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }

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
            res_data = res.json() if response_body else {}
            if not res_data:
                logger.warning("API returned 200 but no data.")
                return {"error": t["no_paymap_data"]}
            
            if isinstance(res_data, list):
                if len(res_data) == 0:
                    logger.warning("API returned an empty list.")
                    return {"error": t["no_paymap_data"]}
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
            raise ValueError(t["no_salary_structure"])
        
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
                    calculation = t["flat_calculation"].format(amount=amount)
                elif calc_type == 2:
                    percentage = get_nested(component, ['amountCalculation', 'percentage'], 0)
                    calculation = t["percentage_calculation"].format(percentage=percentage)
                elif calc_type == 3:
                    formula = component.get('amountCalculation', {}).get('formula', [])
                    formula_parts = []
                    for item in formula:
                        item_percent = item.get('percentage', 0)
                        item_type = get_nested(item, ['typeName', language, 'name'], t["base_default"])
                        formula_parts.append(t["formula_part"].format(percentage=item_percent, type_name=item_type))
                    calculation = " + ".join(formula_parts)
                else:
                    calculation = "N/A"
                filtered_component = {
                    'name': get_nested(component, ['name', language, 'name'], component_type),
                    'monthly': component.get('amount', 0),
                    'annual': component.get('annualAmount', component.get('amount', 0) * 12),
                    'calculation': calculation,
                    'type': get_nested(component, ['type', 'name', language, 'name'], component_type),
                    'is_included_in_salary_structure': component.get('isPartOfSalaryStructure', False),
                    'short_code': short_code
                }
                filtered.append(filtered_component)
            return filtered
        
        earnings = process_components(selected_paymap['earnings'], {'ECASH', 'OVERT'}, t["earning_default"])
        deductions = process_components(selected_paymap['deductions'], {'LOPAY'}, t["deduction_default"])
        
        basic = next((comp for comp in earnings if comp['short_code'] == 'BASIC'), None)
        allowances = [comp for comp in earnings if comp != basic] if basic else earnings.copy()

        reimbursements = []
        for r in selected_paymap.get('reimbursements', []):
            reimbursements.append({
                'name': get_nested(r, ['name', language, 'name'], t["reimbursement_default"]),
                'monthly': r.get('grantAmount', 0),
                'annual': r.get('annualGrantAmount', r.get('grantAmount', 0) * 12)
            })

        social_insurances = []
        for insurance in selected_paymap.get('socialInsurances', []):
            calculated_on = []
            for item in insurance.get('subscriptionFormula', []):
                calculated_on.append(get_nested(item, ['earningTypeName', language, 'name'], t["base_default"]))
            social_insurances.append({
                'name': get_nested(insurance, ['name', language, 'name'], t["social_insurance_default"]),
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
        return {"error": t["invalid_response_format"]}
    except Exception as e:
        logger.error(f"Error fetching employee salary structure: {e}")
        return {"error": str(e)}
    
@traceable
@lru_cache(maxsize=128)
def fetch_user_data(employee_id: str,token:str, language: str = "en") -> str:
    logger.info(f"Fetching user data for employee_id: {employee_id} in language: {language}")
    headers = {'Authorization': f'Bearer {token}'}
    url = f"https://employee8.dev.zoolwork.com/api/Employees/{employee_id}"
    try:
        res = make_request("GET", url, headers)
        if res.status_code == 200:
            data = res.json()
            def get_nested(data, keys, default="N/A", lang=language):
                current = data
                for key in keys:
                    if current is None or (isinstance(current, dict) and key not in current):
                        return default
                    current = current.get(key) if isinstance(current, dict) else current
               
                if isinstance(current, dict) and lang in current:
                    return current[lang].get('name', current[lang].get('fullName', default))
                return current if current is not None else default

           
            employee_info = (
                f"Employee ID: {data.get('id', 'N/A')}, "
                f"Name: {get_nested(data, ['basicInformation', 'employeeNames', language, 'fullName'])}, "
                f"Identification Number: {data.get('identificationNumber', 'N/A')}, "
                f"Employee Code: {data.get('employeeCode', 'N/A')}, "
                f"Email: {get_nested(data, ['basicInformation', 'officialEmail'])}, "
                f"Company: {get_nested(data, ['basicInformation', 'company', 'companyName', language, 'name'])}, "
                f"Status: {'Active' if data.get('isActive', False) else 'Inactive'}, "
                f"Work Location: {get_nested(data, ['workInformation', 'workLocation', 'names', language, 'name'])}, "
                f"Department: {get_nested(data, ['workInformation', 'department', 'names', language, 'name'])}, "
                f"Designation: {get_nested(data, ['workInformation', 'designation', 'names', language, 'name'])}, "
                f"Date of Joining: {get_nested(data, ['workInformation', 'dateOfJoining'])}, "
                f"Source of Hire: {get_nested(data, ['workInformation', 'sourceOfHire'])}, "
                f"Date of Birth: {get_nested(data, ['personalInformation', 'dateOfBirth'])}, "
                f"Nationality: {get_nested(data, ['personalInformation', 'nationality'])}, "
                f"Phone: {get_nested(data, ['personalContactInformation', 'contacts', 0, 'phone', 'number'])}"
            )
            logger.info(f"API call successful for employee_id: {employee_id}")
            return employee_info
        else:
            logger.warning(f"API returned non-200 status: {res.status_code} for employee_id: {employee_id}")
            return f"Error: Received status code {res.status_code} from API."
    except Exception as e:
        logger.error(f"Error fetching user data for employee_id: {employee_id}: {e}")
        return "No data found for this employee."
    
@traceable
@lru_cache(maxsize=128)
def fetch_employee_payroll_data(company_id: str, employee_id: str, start_date: str, end_date: str,token:str) -> dict:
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
            res_data = res.json() if response_body else []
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
                name = get_nested(earning, ['earning', 'name', 'en', 'name'], default='Earning').lower()
                amount = earning.get('netPeyableAmount', 0)
                if "housing" in name:
                    housing += amount
                elif "travel" in name or "transport" in name:  
                    travel += amount

            payroll_data = {
                "employee_name": get_nested(data, ['employeeName', 'en', 'fullName']),
                "employee_code": data.get('employeeCode', 'N/A'),
                "designation": get_nested(data, ['designation', 'names', 'en', 'name']),
                "date_of_joining": data.get('dateOfJoining', 'N/A'),
                "payroll_cycle": get_nested(data, ['payrollSettings', 'monthlyDetails', 'payrollCycle']),
                "payment_date": get_nested(data, ['payrollSettings', 'monthlyDetails', 'paymentReleaseDate']),
                "attendance_period": f"{get_nested(data, ['payrollSettings', 'monthlyDetails', 'attendancePeriod', 'startDate'])} to {get_nested(data, ['payrollSettings', 'monthlyDetails', 'attendancePeriod', 'endDate'])}",
                "days_worked": data.get('paySummaryData', {}).get('daysWorked', 0),
                "absent_days": data.get('paySummaryData', {}).get('absent', 0),
                "currency": get_nested(data, ['payCurrency', 'currencySymbol'], default='SAR'),
                "earnings": [{"name": get_nested(e, ['earning', 'name', 'en', 'name'], default='Earning'), "amount": e.get('netPeyableAmount', 0)} for e in earnings],
                "deductions": [{"name": get_nested(d, ['deduction', 'name', 'en', 'name'], default='Deduction'), "amount": d.get('deductionAmount', 0)} for d in data.get('deductions', [])],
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
def get_payroll_months_for_year(company_id: str, employee_id: str, year: int,token:str) -> list[str]:
    
    headers = {'Authorization': f'Bearer {token}'}
    start_date = f"{year}-01-15T00:00:00Z"
    end_date = f"{year}-12-31T23:59:59Z" 
    endpoint = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/companies/{company_id}/Employees/{employee_id}/Payrolls/?payrollStartDate={start_date}&payrollEndDate={end_date}"
    
    try:
        res=make_request("GET", endpoint, headers)
        if res.status_code == 200:
            data = res.json()
            if not data:
                return []
            
            month_names = {
                1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
                7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"
            }
            available_months = set()
            for payroll in data:
                end_date_str = payroll.get('payrollSettings', {}).get('monthlyDetails', {}).get('attendancePeriod', {}).get('endDate', '')
                if end_date_str:
                    end_date = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                    if end_date.year == year:
                        available_months.add(month_names[end_date.month])
            return sorted(list(available_months))
        else:
            logger.error(f"Error fetching payroll months: Status {res.status_code}")
            return []
    except Exception as e:
        logger.error(f"Error in get_payroll_months_for_year: {e}")
        return []

def get_paymap_data(employee_id: str, start_date_str: str, end_date_str: str, auth_token: str, language: str = "en"):
    
    headers = {"Authorization": f"Bearer {auth_token}"}
    endpoint = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/employees/paymap?employeeId={employee_id}&includeDetails=true"
    logger.info(f"Requesting API URL: {endpoint}")
    
    try:
        res = make_request("GET", endpoint, headers)
        response_body = res.text
        logger.info(f"API Response Status: {res.status_code}, Body: {response_body[:100]}...")
        
        if res.status_code == 200:
            res_data = res.json() if response_body else {}
            if not res_data:
                logger.warning("API returned 200 but no data.")
                return {"error": "No paymap data found for this period"}
            
            if isinstance(res_data, list):
                if len(res_data) == 0:
                    logger.warning("API returned an empty list.")
                    return {"error": "No paymap data found for this period"}
                data = res_data[0]
            else:
                data = res_data
            
            return data 
        else:
            logger.error(f"API error: Status {res.status_code}")
            return {"error": f"API error: Status {res.status_code}"}
    except Exception as e:
        logger.error(f"Error in get_salary_structure: {e}")
        return {"error": str(e)}