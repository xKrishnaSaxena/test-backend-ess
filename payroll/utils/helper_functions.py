from config.translations_config import load_translations
from datetime import datetime,timedelta
from langsmith import traceable
from config.logging_config import logger
from typing import Optional
translations=load_translations()

month_numbers = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
}
def get_payroll_period(month_str: str, year_str: str) -> tuple[str, str]:
    month_str = month_str.lower()
    if month_str not in month_numbers:
        raise ValueError(f"Invalid month: {month_str}")
    month = month_numbers[month_str]
    if(year_str == None):
        year = datetime.now().year
        year_str=str(year)
    else:
        year = int(year_str)
    
    start_date = datetime(year, month, 1, 0, 0, 0)
    end_date = start_date + timedelta(days=1) - timedelta(seconds=1)
    
    return start_date.isoformat() + "Z", end_date.isoformat() + "Z"

@traceable
def get_comparison_table_data(
    payroll_data1: dict, 
    payroll_data2: dict, 
    month1: str, 
    month2: str, 
    language: str = "en"
) -> dict:
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}
    api_currency = payroll_data1.get("currency", "SAR")
    
    currency_label = t["currency_label"]
    
    year1 = payroll_data1.get("year", t["unknown_year"])
    year2 = payroll_data2.get("year", t["unknown_year"])
    
    month1_display = t["months"].get(month1.lower(), month1.capitalize()) if language == "ar" else month1.capitalize()
    month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
    
    title = t["comparison_title"].format(month1=month1_display, year1=year1, month2=month2_display, year2=year2)
    headers = [
        t["component_header"],
        t["month_header"].format(month=month1_display, currency=currency_label),
        t["month_header"].format(month=month2_display, currency=currency_label),
        t["difference_header"].format(currency=currency_label)
    ]
    
    table_data = {
        "type": "table",
        "title": title,
        "headers": headers,
        "rows": []
    }
    
    earnings1 = {e["name"]: e["amount"] for e in payroll_data1.get("earnings", [])}
    earnings2 = {e["name"]: e["amount"] for e in payroll_data2.get("earnings", [])}
    all_earnings = set(earnings1.keys()).union(earnings2.keys())
    
    for name in all_earnings:
        amount1 = earnings1.get(name, 0)
        amount2 = earnings2.get(name, 0)
        diff = amount2 - amount1
        table_data["rows"].append({
            "component": name,
            "month1": f"{amount1:.2f}",
            "month2": f"{amount2:.2f}",
            "difference": f"{diff:.2f}"
        })

    table_data["rows"].append({
        "component": t["total_earnings_label"],
        "month1": f"{payroll_data1.get('total_earnings', 0):.2f}",
        "month2": f"{payroll_data2.get('total_earnings', 0):.2f}",
        "difference": f"{payroll_data2.get('total_earnings', 0) - payroll_data1.get('total_earnings', 0):.2f}"
    })
    
    deductions1 = {d["name"]: d["amount"] for d in payroll_data1.get("deductions", [])}
    deductions2 = {d["name"]: d["amount"] for d in payroll_data2.get("deductions", [])}
    all_deductions = set(deductions1.keys()).union(deductions2.keys())
    
    for name in all_deductions:
        amount1 = deductions1.get(name, 0)
        amount2 = deductions2.get(name, 0)
        diff = amount2 - amount1
        table_data["rows"].append({
            "component": name,
            "month1": f"{amount1:.2f}",
            "month2": f"{amount2:.2f}",
            "difference": f"{diff:.2f}"
        })

    table_data["rows"].append({
        "component": t["total_deductions_label"],
        "month1": f"{payroll_data1.get('total_deductions', 0):.2f}",
        "month2": f"{payroll_data2.get('total_deductions', 0):.2f}",
        "difference": f"{payroll_data2.get('total_deductions', 0) - payroll_data1.get('total_deductions', 0):.2f}"
    })
    
    table_data["rows"].append({
        "component": t["net_pay_label"],
        "month1": f"{payroll_data1.get('net_pay', 0):.2f}",
        "month2": f"{payroll_data2.get('net_pay', 0):.2f}",
        "difference": f"{payroll_data2.get('net_pay', 0) - payroll_data1.get('net_pay', 0):.2f}"
    })
    
    return table_data

@traceable
def get_comparison_graph_data(
    payroll_data1: dict, 
    payroll_data2: dict, 
    month1: str, 
    month2: str, 
    field: str = "net_pay",
    language: str = "en"
) -> dict:
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}
    api_currency = payroll_data1.get("currency", "SAR")
    currency_label = t["currency_label"]
    
    year1 = payroll_data1.get("year", t["unknown_year"])
    year2 = payroll_data2.get("year", t["unknown_year"])
    
    month1_display = t["months"].get(month1.lower(), month1.capitalize()) if language == "ar" else month1.capitalize()
    month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
    
    field_lower = field.lower()
    field_mappings = t["field_mappings"]
    
    if field_lower in field_mappings:
        data_key, label = field_mappings[field_lower]["key"], field_mappings[field_lower]["label"].format(currency=currency_label)
        data1 = payroll_data1.get(data_key, 0)
        data2 = payroll_data2.get(data_key, 0)
    else:
        earnings1 = {e["name"].lower(): e["amount"] for e in payroll_data1.get("earnings", [])}
        earnings2 = {e["name"].lower(): e["amount"] for e in payroll_data2.get("earnings", [])}
        deductions1 = {d["name"].lower(): d["amount"] for d in payroll_data1.get("deductions", [])}
        deductions2 = {d["name"].lower(): d["amount"] for d in payroll_data2.get("deductions", [])}

        if field_lower in earnings1 or field_lower in earnings2:
            data1 = earnings1.get(field_lower, 0)
            data2 = earnings2.get(field_lower, 0)
            label = t["custom_field_label"].format(field=field.capitalize(), currency=currency_label)
        elif field_lower in deductions1 or field_lower in deductions2:
            data1 = deductions1.get(field_lower, 0)
            data2 = deductions2.get(field_lower, 0)
            label = t["custom_field_label"].format(field=field.capitalize(), currency=currency_label)
        else:
            logger.warning(f"[get_comparison_graph_data] Field '{field}' not found. Defaulting to 'net_pay'.")
            data_key, label = field_mappings["net_pay"]["key"], field_mappings["net_pay"]["label"].format(currency=currency_label)
            data1 = payroll_data1.get(data_key, 0)
            data2 = payroll_data2.get(data_key, 0)

    graph_title = t["graph_title"].format(label=label)

    graph_data = {
        "type": "graph",
        "title": graph_title,
        "labels": [f"{month1_display} {year1}", f"{month2_display} {year2}"],
        "datasets": [
            {
                "label": label,
                "data": [data1, data2],
                "backgroundColor": ["rgba(188, 189, 249, 1)", "rgba(84, 87, 205, 1)"]
            }
        ]
    }
    return graph_data

def get_salary_structure_table_data(salary_structure: dict, language: str = "en") -> dict:
    translations_arr = translations.get(language, translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["chat"], **translations_arr["leave"] }

    table_data = {
        "type": "table",
        "title": t["title"],
        "headers": t["headers"],
        "rows": []
    }

    def format_amount(value):
        return f"{value:,.2f}" if isinstance(value, (int, float)) else value

    rows = []
    if salary_structure.get('basic') or salary_structure.get('allowances'):
        rows.append({"component": t["sections"]["earnings"], "is_section": True})
        if salary_structure.get('basic'):
            basic = salary_structure['basic']
            rows.append({
                "component": t["basic_component"].format(name=basic['name']),
                "calculation": t["calculation_flat_heading"],
                "monthly": f"{format_amount(basic['monthly'])}",
                "annual": format_amount(basic['annual'])
            })

        if salary_structure.get('allowances'):
            for allowance in salary_structure['allowances']:
                rows.append({
                    "component": t["allowance_component"].format(name=allowance['name']),
                    "calculation": f"{allowance['calculation']}%",
                    "monthly": f"{format_amount(allowance['monthly'])}",
                    "annual": format_amount(allowance['annual'])
                })
    if salary_structure.get('social_insurances'):
        rows.append({"component": t["sections"]["statutory"], "is_section": True})
        if salary_structure.get('social_insurances'):
            for insurance in salary_structure['social_insurances']:
                basic_annual = salary_structure['basic']['annual'] if salary_structure.get('basic') else 0
                employer_annual = float(insurance['employer_contribution'].strip('%')) * 0.01 * basic_annual
                employee_annual = float(insurance['employee_contribution'].strip('%')) * 0.01 * basic_annual
                rows.append({
                    "component": t["employer_contribution"].format(name=insurance['name']),
                    "calculation": insurance['employer_contribution'],
                    "monthly": "--",
                    "annual": format_amount(employer_annual)
                })
                rows.append({
                    "component": t["employee_contribution"].format(name=insurance['name']),
                    "calculation": insurance['employee_contribution'],
                    "monthly": "--",
                    "annual": format_amount(employee_annual)
                })
    if salary_structure.get('deductions'):
        rows.append({"component": t["sections"]["deductions"], "is_section": True})
        if salary_structure.get('deductions'):
            for deduction in salary_structure['deductions']:
                rows.append({
                    "component": deduction['name'],
                    "calculation": deduction['calculation'],
                    "monthly": f"{format_amount(deduction['monthly'])}",
                    "annual": format_amount(deduction['annual'])
                })
    if salary_structure.get('total_ctc'):
        ctc = salary_structure['total_ctc']
        rows.append({
            "component": t["ctc_label"],
            "calculation": "",
            "monthly": "",
            "annual": t["ctc_annual"].format(amount=format_amount(ctc['annual']))
        })

    table_data["rows"] = rows
    return table_data

@traceable
def get_payroll_table_data(payroll_data: dict,language: str = "en", exclude_rows: Optional[str] = None) -> dict:
    currency = payroll_data.get("currency", "SAR")
    month = payroll_data.get("month", "Unknown Month").capitalize()
    year = payroll_data.get("year", "Unknown Year")
    
    currency_label = "SAR" if language == "en" else "ريال سعودي"

    if language == "en":
        title = f"Salary Breakdown for {month} {year}"
        headers = ["Component", f"Amount ({currency_label})"]
        total_earnings_label = "Total Earnings"
        total_deductions_label = "Total Deductions"
        net_pay_label = "Net Pay"
    else: 
        title = f"تفاصيل الراتب لشهر {month} {year}"
        headers = ["المكون", f"المبلغ ({currency_label})"]
        total_earnings_label = "إجمالي المستحقات"
        total_deductions_label = "إجمالي الخصومات"
        net_pay_label = "صافي الأجر"

    table_data = {
        "type": "table",
        "title": title,
        "headers": headers,
        "rows": []
    }

    for earning in payroll_data.get("earnings", []):
        name = earning.get("name", "Earning" if language=="en" else "بدل")
        if exclude_rows and exclude_rows.lower() in name.lower():
            continue
        table_data["rows"].append({"component": name, "amount": f"{earning.get('amount', 0):.2f}"})

    table_data["rows"].append({"component": total_earnings_label, "amount": f"{payroll_data.get('total_earnings', 0):.2f}"})
    
    for deduction in payroll_data.get("deductions", []):
        name = deduction.get("name", "Deduction" if language=="en" else "خصم")
        if exclude_rows and exclude_rows.lower() in name.lower():
            continue
        table_data["rows"].append({"component": name, "amount": f"{deduction.get('amount', 0):.2f}"})

    table_data["rows"].append({"component": total_deductions_label, "amount": f"{payroll_data.get('total_deductions', 0):.2f}"})
    table_data["rows"].append({"component": net_pay_label, "amount": f"{payroll_data.get('net_pay', 0):.2f}"})
    
    return table_data