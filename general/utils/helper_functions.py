from datetime import datetime,timedelta
month_numbers = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
}

def format_salary_structure(salary_structure):
    if "error" in salary_structure:
        return salary_structure["error"]
    
    basic = salary_structure.get("basic", {})
    allowances = salary_structure.get("allowances", [])
    deductions = salary_structure.get("deductions", [])
    social_insurances = salary_structure.get("social_insurances", [])
    total_ctc = salary_structure.get("total_ctc", {})
    
    lines = []
    if basic:
        lines.append("Basic Salary:")
        lines.append(f"- Name: {basic.get('name', 'N/A')}")
        lines.append(f"- Monthly: {basic.get('monthly', 0)}")
        lines.append(f"- Annual: {basic.get('annual', 0)}")
        lines.append(f"- Calculation: {basic.get('calculation', 'N/A')}")
    
    if allowances:
        lines.append("\nAllowances:")
        for allowance in allowances:
            lines.append(f"- {allowance.get('name', 'N/A')}: Monthly: {allowance.get('monthly', 0)}, Calculation: {allowance.get('calculation', 'N/A')}")
    
    if deductions:
        lines.append("\nDeductions:")
        for deduction in deductions:
            lines.append(f"- {deduction.get('name', 'N/A')}: Monthly: {deduction.get('monthly', 0)}, Calculation: {deduction.get('calculation', 'N/A')}")
    
    if social_insurances:
        lines.append("\nSocial Insurances:")
        for insurance in social_insurances:
            lines.append(f"- {insurance.get('name', 'N/A')}: Employee Contribution: {insurance.get('employee_contribution', '0%')}, Calculated on: {', '.join(insurance.get('calculated_on', ['N/A']))}")
    
    if total_ctc:
        lines.append("\nTotal CTC:")
        lines.append(f"- Monthly: {total_ctc.get('annual', 0)/12}")
        lines.append(f"- Annual: {total_ctc.get('annual', 0)}")
    
    return "\n".join(lines)


def get_payroll_period(month_str: str, year_str: str) -> tuple[str, str]:
    month_str = month_str.lower()
    if month_str not in month_numbers:
        raise ValueError(f"Invalid month: {month_str}")
    month = month_numbers[month_str]
    year = int(year_str)
    
    start_date = datetime(year, month, 1, 0, 0, 0)
    end_date = start_date + timedelta(days=1) - timedelta(seconds=1)
    
    return start_date.isoformat() + "Z", end_date.isoformat() + "Z"

def format_payroll_data(payroll_data: dict) -> str:
    report = [
        f"Employee Name: {payroll_data['employee_name']}",
        f"Employee Code: {payroll_data['employee_code']}",
        f"Designation: {payroll_data['designation']}",
        f"Date of Joining: {payroll_data['date_of_joining']}",
        f"Payroll Cycle: {payroll_data['payroll_cycle']}",
        f"Payment Date: {payroll_data['payment_date']}",
        f"Attendance Period: {payroll_data['attendance_period']}",
        f"Days Worked: {payroll_data['days_worked']}",
        f"Absent Days: {payroll_data['absent_days']}",
        f"Currency: {payroll_data['currency']}",
        "Earnings:",
    ]
    for e in payroll_data['earnings']:
        report.append(f"- {e['name']}: {payroll_data['currency']} {e['amount']:.2f}")
    report.append(f"Total Earnings: {payroll_data['currency']} {payroll_data['total_earnings']:.2f}")
    report.append("Deductions:")
    for d in payroll_data['deductions']:
        report.append(f"- {d['name']}: {payroll_data['currency']} {d['amount']:.2f}")
    report.append(f"Total Deductions: {payroll_data['currency']} {payroll_data['total_deductions']:.2f}")
    report.append(f"Net Pay: {payroll_data['currency']} {payroll_data['net_pay']:.2f}")
    return "\n".join(report)