from state import State
from langsmith import traceable
from langchain_core.messages import HumanMessage,AIMessage
from datetime import datetime,timedelta
from general.agents.general_agents import (payslip_retrieval)
from payroll.utils.api_utils import get_salary_structure,fetch_employee_payroll_data
from config.translations_config import load_translations
from config.llm_config import llm
from config.logging_config import logger
from payroll.utils.helper_functions import get_comparison_graph_data,get_comparison_table_data,get_payroll_period,get_payroll_table_data,get_salary_structure_table_data
translations = load_translations()

@traceable
def payroll_router(state: State):
    user_query = state["messages"][-1].content.strip()
    language = state.get("language", "en")
    prompt = f"""
Classify the user’s message into EXACTLY one of these payroll-related categories:

1) "display_payroll_table,<month>,<year>" or "display_payroll_table,<month>" or "display_payroll_table" 
   if the user asks for a detailed salary breakdown table for a single period (e.g., "Show salary breakdown for January 2025" or "إظهار تفاصيل الرواتب لشهر يناير 2025").

2) "modify_payroll_table,<month>,<year>,<exclude>" or "modify_payroll_table,<month>,<exclude>" or "modify_payroll_table,,<exclude>"
   if the user asks to modify a salary breakdown table by excluding rows (e.g., "Show salary breakdown for January without personal loan" or "إظهار تفاصيل الرواتب لشهر يناير بدون القرض الشخصي").

3) "compare_payroll_table,<month1>,<year1>,<month2>,<year2>" 
   if the user asks to compare salary breakdowns between two months as a table (e.g., "Compare salary breakdown of January 2025 and February 2025" or "مقارنة تفاصيل الرواتب لشهر يناير 2025 وفبراير 2025"). 
   This is the default for comparisons unless a graph is explicitly requested.

4) "compare_payroll_graph,<month1>,<year1>,<month2>,<year2>,<field>" 
   if the user explicitly asks to compare payroll data between two months with a graph (e.g., "Compare January and February with graph for net pay" or "مقارنة يناير وفبراير برسم بياني للراتب الصافي"). 
   <field> can be "net_pay" (default), "earnings", "deductions", "housing", "travel", "days_worked", "absent_days", 
   or any specific earning/deduction name. Extract the field if specified; otherwise, default to "net_pay". 
   Requires "graph" or "chart" (or "رسم بياني" in Arabic) in the query.

5) "display_salary_structure,<month>,<year>" or "display_payroll_table,<month>" or "display_salary_structure"  - For salary component structures for a single period (e.g., "Show my salary components", 
   "إظهار مكونات الراتب","Show me my salary structure","أرني هيكل الراتب الخاص بي"," "What's included in my CTC?", "ما هي مكونات التعويضات؟")

6) "payroll_out_of_scope" if the request doesn’t fit any of the above payroll visualization categories.

*New Rules for Salary Structure:*
- Use "display_salary_structure" for requests about:
  - Salary components breakdown
  - CTC structure
  - Allowance/deduction calculations
  - Annual salary breakdown
  - Insurance contributions
  - Terms like "هيكل الراتب", "مكونات التعويضات", "salary structure", "CTC details"

*Examples:*
- "Show my salary components" → "display_salary_structure"
- "ما هي مكونات الراتب الأساسية؟" → "display_salary_structure"
- "Explain my CTC structure" → "display_salary_structure"
- "كيف يتم حساب بدل السكن؟" → "display_salary_structure"
- "What's included in my total compensation?" → "display_salary_structure"

*Rules for classification:*
- Detect the language of the query and handle it accordingly.
- If the user mentions a specific month (e.g., "January" or "يناير") or year (e.g., "2025"), include it in the classification.
- If the month is a relative term like "this month" ("الشهر الحالي"), "last month" ("الشهر الماضي"), or "next month" ("الشهر القادم"), leave it blank (e.g., "compare_payroll_table,<month1>,<year1>,,") to let the downstream node infer it.
- If no year is specified with an explicit month, use the current year (2025); for relative terms, leave the year blank unless explicitly stated.
- For exclusions, use the exact term (e.g., "personal loan" or "القرض الشخصي").
- If the query includes "breakdown" or "تفاصيل الرواتب" and compares two periods, default to "compare_payroll_table" unless "graph" or "رسم بياني" is mentioned.
- If a field is mentioned in a comparison without "graph" or "رسم بياني", treat it as a table comparison.

*Arabic Month Names:*
- يناير (January), فبراير (February), مارس (March), أبريل (April), مايو (May), يونيو (June), 
  يوليو (July), أغسطس (August), سبتمبر (September), أكتوبر (October), نوفمبر (November), ديسمبر (December).

*Examples:*
- "Show salary breakdown for January 2025" -> "display_payroll_table,january,2025"
- "إظهار تفاصيل الرواتب لشهر يناير 2025" -> "display_payroll_table,january,2025"
- "Compare salary breakdown of last month and Dec 2025" -> "compare_payroll_table,,2025,december,2025"
- "مقارنة تفاصيل الرواتب للشهر الماضي وديسمبر 2025" -> "compare_payroll_table,,2025,december,2025"
- "Compare July and August with graph for days worked" -> "compare_payroll_graph,july,2025,august,2025,days_worked"
- "مقارنة يوليو وأغسطس برسم بياني لأيام العمل" -> "compare_payroll_graph,july,2025,august,2025,days_worked"
- "إظهار تفاصيل الرواتب لشهر أغسطس 2025 والشهر الماضي" -> "compare_payroll_table,august,2025,,"
- "Compare last month and this month with graph for tax" -> "compare_payroll_graph,,,,,tax"

User’s Message:
{user_query}
"""
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        intent_str = response.content.strip().lower()
        logger.info(f"[payroll_router] classification: {intent_str}")

        intent_parts = intent_str.split(',')
        action = intent_parts[0].strip()

        if action == "payroll_out_of_scope" or intent_str == "unclassifiable":
            return {
                "messages": state["messages"],
                "action": "payroll_out_of_scope",
                "month": None,
                "year": None,
                "show_table": False,
                "widget": None,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None
            }
        elif action == "display_payroll_table":
            month = intent_parts[1].strip() if len(intent_parts) > 1 and intent_parts[1] else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 and intent_parts[2] else None
            return {
                "messages": state["messages"],
                "action": "display_payroll_table",
                "month": month,
                "year": year,
                "show_table": True,
                "widget": None,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": False,
                "month2": None,
                "year2": None
            }
        elif action == "display_salary_structure":
            month = intent_parts[1].strip() if len(intent_parts) > 1 and intent_parts[1] else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 and intent_parts[2] else None
            return {
                "messages": state["messages"],
                "action": "display_salary_structure",
                "month": month,
                "year": year,
                "show_table": True,
                "widget": None,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": False,
                "month2": None,
                "year2": None
            }
        elif action == "modify_payroll_table":
            month = intent_parts[1].strip() if len(intent_parts) > 1 and intent_parts[1] else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 and intent_parts[2] else None
            exclude = intent_parts[3].strip() if len(intent_parts) > 3 and intent_parts[3] else None
            return {
                "messages": state["messages"],
                "action": "modify_payroll_table",
                "month": month,
                "year": year,
                "show_table": True,
                "widget": None,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": exclude,
                "compare_months": False,
                "month2": None,
                "year2": None
            }
        elif action == "compare_payroll_table":
            month = intent_parts[1].strip() if len(intent_parts) > 1 and intent_parts[1] else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 and intent_parts[2] else None
            month2 = intent_parts[3].strip() if len(intent_parts) > 3 and intent_parts[3] else None
            year2 = intent_parts[4].strip() if len(intent_parts) > 4 and intent_parts[4] else None
            return {
                "messages": state["messages"],
                "action": "compare_payroll_table",
                "month": month,
                "year": year,
                "show_table": True,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": True,
                "month2": month2,
                "year2": year2
            }
        elif action == "compare_payroll_graph":
            month = intent_parts[1].strip() if len(intent_parts) > 1 and intent_parts[1] else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 and intent_parts[2] else None
            month2 = intent_parts[3].strip() if len(intent_parts) > 3 and intent_parts[3] else None
            year2 = intent_parts[4].strip() if len(intent_parts) > 4 and intent_parts[4] else None
            field = intent_parts[5].strip() if len(intent_parts) > 5 and intent_parts[5] else "net_pay"
            return {
                "messages": state["messages"],
                "action": "compare_payroll_graph",
                "month": month,
                "year": year,
                "show_table": False,
                "show_graph": True,
                "payslip_data_url": None,
                "exclude_rows": None,
                "widget": None,
                "compare_months": True,
                "month2": month2,
                "year2": year2,
                "field": field
            }
        else:
            return {
                "messages": state["messages"],
                "action": "payroll_out_of_scope",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "widget": None,
                "compare_months": None,
                "month2": None,
                "year2": None
            }
    except Exception as e:
        logger.error(f"Error in payroll_router: {e}")
        return {
            "messages": state["messages"],
            "action": "payroll_out_of_scope",
            "month": None,
            "year": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "widget": None,
            "compare_months": None,
            "month2": None,
            "year2": None
        }

@traceable
def display_salary_structure(state: dict):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}

    employee_id = state["employee_id"]
    language = state.get("language", "en")
    last_user_message = state["messages"][-1].content if state["messages"] else ""
    current_date = datetime.now()
    month = state.get("month")
    year = state.get("year")
    try:
        if not month or not year:
            user_query_lower = last_user_message.lower()  
            if "current month" in user_query_lower or "this month" in user_query_lower:
                month = current_date.strftime("%B").lower()
                year = str(current_date.year)
            elif "last month" in user_query_lower or "previous month" in user_query_lower:
                last_month_date = current_date.replace(day=1) - timedelta(days=1)
                month = last_month_date.strftime("%B").lower()
                year = str(last_month_date.year)
            elif "next month" in user_query_lower:
                if current_date.month == 12:
                    next_month_date = current_date.replace(year=current_date.year + 1, month=1)
                else:
                    next_month_date = current_date.replace(month=current_date.month + 1)
                month = next_month_date.strftime("%B").lower()
                year = str(next_month_date.year)
            else:
                prompt_extract = t["prompt_extract"].format(user_query=last_user_message)
                try:
                    response = llm.invoke([HumanMessage(content=prompt_extract)])
                    extraction = response.content.strip().lower()
                    logger.info(f"[small_talk] month/year extraction: {extraction}")
                    
                    if "month:" in extraction:
                        month_part = extraction.split("month:")[1].split(",")[0].strip()
                        if month_part != "none":
                            month = month_part
                    
                    if "year:" in extraction:
                        year_part = extraction.split("year:")[1].strip()
                        if year_part != "none":
                            year = year_part
                except Exception as e:
                    logger.error(f"Error extracting month/year in small_talk: {e}")
        if month and year:
            salary_month = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
            salary_year = year
        else:
            salary_month = t["months"].get(current_date.strftime("%B").lower(), current_date.strftime("%B").capitalize()) if language == "ar" else current_date.strftime("%B").capitalize()
            salary_year = str(current_date.year)
        try:
            start_date, end_date = get_payroll_period(month or current_date.strftime("%B").lower(), year or str(current_date.year))
            salary_data = get_salary_structure(
                employee_id=employee_id,
                start_date_str=start_date,
                end_date_str=end_date,
                auth_token=state["token"],
                language=language
            )
        except ValueError as e:
            salary_data = {"error": str(e)}
        
        if "error" in salary_data:
            error_msg = t["error_prefix"].format(error=salary_data["error"])
            return {
                "messages": state["messages"] + [AIMessage(content=error_msg)],
                "action": None,
                "widget": None
            }
        
        table_data = get_salary_structure_table_data(salary_data, language)
        table_widget = {"widget": table_data}

        success_msg = t["success_msg"].format(month=salary_month, year=salary_year)

        return {
            "messages": state["messages"] + [AIMessage(content=success_msg)],
            "action": None,
            "widget": table_widget,
            "show_table": True,
            "loading_message": None
        }

    except Exception as e:
        error_msg = t["error_prefix"].format(error=str(e))
        logger.error(error_msg)
        return {
            "messages": state["messages"] + [AIMessage(content=error_msg)],
            "action": None,
            "widget": None
        }
        
@traceable
def display_payroll_table(state: State):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}

    month = state.get("month")
    year = state.get("year", str(datetime.now().year))
    company_id = state.get("company_id")
    employee_id = state.get("employee_id")
    language = state.get("language", "en")

    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_query = user_messages[-1].content.lower() if user_messages else ""

    if not month:
        current_date = datetime.now()
        if t.get("current_month_keyword", "current month") in user_query or t.get("this_month_keyword", "this month") in user_query:
            month = current_date.strftime("%B").lower()
            year = str(current_date.year)
        elif t.get("last_month_keyword", "last month") in user_query or t.get("previous_month_keyword", "previous month") in user_query:
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month = last_month_date.strftime("%B").lower()
            year = str(last_month_date.year)
        elif t.get("next_month_keyword", "next month") in user_query:
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month = next_month_date.strftime("%B").lower()
            year = str(next_month_date.year)
        else:
            return {
                "messages": state["messages"] + [AIMessage(content=t.get("specify_month", "Please specify which month's payroll data you'd like to see."))],
                "action": None,
                "loading_message": None
            }

    try:
        start_date, end_date = get_payroll_period(month, year)
        payroll_data = fetch_employee_payroll_data(company_id, employee_id, start_date, end_date, token=state["token"], language=language)
        payroll_data["month"] = month
        payroll_data["year"] = year
    except ValueError as e:
        error_message = t.get("payroll_error", "Error for {month} {year}: {error}").format(
            month=month.capitalize(), year=year, error=str(e)
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    if "error" in payroll_data:
        error_message = t.get("no_payroll_data", "No payroll data found for {month} {year}: {error}\nPlease try a different month or contact support if the issue persists.").format(
            month=t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize(),
            year=year,
            error=payroll_data["error"]
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    if language == "ar":
        payroll_data["month"] = t["months"].get(month.lower(), month.capitalize())

    table_data = get_payroll_table_data(payroll_data, language)
    table_widget = {"widget": table_data}

    payslip_result = payslip_retrieval(state)
    pdf_widget = payslip_result.get("widget")

    combined_widget = {
        "table_widget": table_widget,
        "pdf_widget": pdf_widget
    }

    success_message = t.get("payslip_ready", "Your payroll table for {month} {year} is ready.").format(
        month=t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize(),
        year=year
    )

    return {
        "messages": state["messages"] + [AIMessage(content=success_message)],
        "action": None,
        "widget": combined_widget,
        "show_table": False,
        "show_graph": False,
        "payslip_data_url": None,
        "exclude_rows": None,
        "compare_months": None,
        "month2": None,
        "year2": None,
        "loading_message": None
    }

@traceable
def modify_payroll_table(state: State):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}
  
    month = state.get("month")
    year = state.get("year", str(datetime.now().year))
    exclude_rows = state.get("exclude_rows")
    company_id = state.get("company_id")
    employee_id = state.get("employee_id")
    language = state.get("language", "en")

    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_query = user_messages[-1].content.lower() if user_messages else ""
    logger.info(f"[modify_payroll_table] User query: {user_query}, Initial month: {month}, year: {year}, exclude: {exclude_rows}")

    if month and month.strip().startswith("<") and month.strip().endswith(">"):
        month = None
    if exclude_rows and exclude_rows.strip().startswith("<") and exclude_rows.strip().endswith(">"):
        exclude_rows = None

    if not month:
        current_date = datetime.now()
        logger.info(f"[modify_payroll_table] Current date: {current_date}")
        if t.get("current_month_keyword", "current month") in user_query or t.get("this_month_keyword", "this month") in user_query:
            month = current_date.strftime("%B").lower()
            year = str(current_date.year)
        elif t.get("last_month_keyword", "last month") in user_query or t.get("previous_month_keyword", "previous month") in user_query:
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month = last_month_date.strftime("%B").lower()
            year = str(last_month_date.year)
        elif t.get("next_month_keyword", "next month") in user_query:
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month = next_month_date.strftime("%B").lower()
            year = str(next_month_date.year)
        else:
            logger.info("[modify_payroll_table] No relative month detected, prompting user")
            return {
                "messages": state["messages"] + [AIMessage(content=t.get("specify_month_to_modify", "Please specify which month's payroll data you'd like to modify."))],
                "action": None,
                "loading_message": None
            }
        logger.info(f"[modify_payroll_table] Inferred month: {month}, year: {year}")

    if not year or not year.strip():
        logger.info("[modify_payroll_table] Year missing or empty")
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        return {
            "messages": state["messages"] + [AIMessage(content=t.get("specify_year", "Please specify the year for {month}'s payroll data.").format(month=month_display))],
            "action": None,
            "loading_message": None
        }

    try:
        start_date, end_date = get_payroll_period(month, year)
        logger.info(f"[modify_payroll_table] Calculated payroll period: {start_date} to {end_date}")
        payroll_data = fetch_employee_payroll_data(company_id, employee_id, start_date, end_date, token=state["token"], language=language)
        payroll_data["month"] = month
        payroll_data["year"] = year
    except ValueError as e:
        logger.error(f"[modify_payroll_table] ValueError in get_payroll_period: {str(e)}")
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        error_message = t.get("payroll_error", "Error for {month} {year}: {error}").format(
            month=month_display, year=year, error=str(e)
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    if "error" in payroll_data:
        logger.error(f"[modify_payroll_table] Payroll data error: {payroll_data['error']}")
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        error_message = t.get("no_payroll_data", "No payroll data found for {month} {year}: {error}\nPlease try a different month or contact support if the issue persists.").format(
            month=month_display, year=year, error=payroll_data["error"]
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    if language == "ar":
        payroll_data["month"] = t["months"].get(month.lower(), month.capitalize())

    table_data = get_payroll_table_data(payroll_data, language, exclude_rows=exclude_rows)
    payslip_result = payslip_retrieval(state)
    pdf_widget = payslip_result.get("widget")

    combined_widget = {
        "widget": {
            "table_widget": table_data,
            "pdf_widget": pdf_widget
        }
    }

    month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
    success_message = t.get("modified_payslip_ready", "Your modified payroll table for {month} {year} is ready.").format(
        month=month_display, year=year
    )

    return {
        "messages": state["messages"] + [AIMessage(content=success_message)],
        "action": None,
        "widget": combined_widget,
        "show_table": False,
        "show_graph": False,
        "payslip_data_url": None,
        "exclude_rows": None,
        "compare_months": None,
        "month2": None,
        "year2": None,
        "loading_message": None
    }
    
@traceable
def compare_payroll_table(state: State):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}
 
    month = state.get("month")
    year = state.get("year", str(datetime.now().year))
    month2 = state.get("month2")
    year2 = state.get("year2", year)
    company_id = state.get("company_id")
    employee_id = state.get("employee_id")
    language = state.get("language", "en")

    current_date = datetime.now()

    if not month:
        user_query = state["messages"][-1].content.lower()
        if t.get("current_month_keyword", "current month") in user_query or t.get("this_month_keyword", "this month") in user_query:
            month = current_date.strftime("%B").lower()
            year = str(current_date.year)
        elif t.get("last_month_keyword", "last month") in user_query or t.get("previous_month_keyword", "previous month") in user_query:
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month = last_month_date.strftime("%B").lower()
            year = str(last_month_date.year)
        elif t.get("next_month_keyword", "next month") in user_query:
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month = next_month_date.strftime("%B").lower()
            year = str(next_month_date.year)
        else:
            return {
                "messages": state["messages"] + [AIMessage(content=t.get("specify_first_month", "Please specify the first month for comparison."))],
                "action": None,
                "loading_message": None
            }

    if not month2:
        user_query = state["messages"][-1].content.lower()
        if t.get("last_month_keyword", "last month") in user_query or t.get("previous_month_keyword", "previous month") in user_query:
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month2 = last_month_date.strftime("%B").lower()
            year2 = str(last_month_date.year)
        elif t.get("next_month_keyword", "next month") in user_query:
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month2 = next_month_date.strftime("%B").lower()
            year2 = str(next_month_date.year)
        elif t.get("current_month_keyword", "current month") in user_query or t.get("this_month_keyword", "this month") in user_query:
            month2 = current_date.strftime("%B").lower()
            year2 = str(current_date.year)
        else:
            return {
                "messages": state["messages"] + [AIMessage(content=t.get("specify_second_month", "Please specify the second month for comparison."))],
                "action": None,
                "loading_message": None
            }

    try:
        start_date1, end_date1 = get_payroll_period(month, year)
        payroll_data1 = fetch_employee_payroll_data(company_id, employee_id, start_date1, end_date1, token=state["token"], language=language)
        payroll_data1["month"] = month
        payroll_data1["year"] = year
    except ValueError as e:
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        error_message = t.get("payroll_error", "Error for {month} {year}: {error}").format(
            month=month_display, year=year, error=str(e)
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    try:
        start_date2, end_date2 = get_payroll_period(month2, year2)
        payroll_data2 = fetch_employee_payroll_data(company_id, employee_id, start_date2, end_date2, token=state["token"], language=language)
        payroll_data2["month"] = month2
        payroll_data2["year"] = year2
    except ValueError as e:
        month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
        error_message = t.get("payroll_error", "Error for {month} {year}: {error}").format(
            month=month2_display, year=year2, error=str(e)
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    if "error" in payroll_data1 or "error" in payroll_data2:
        error_msg = []
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
        if "error" in payroll_data1:
            error_msg.append(
                t.get("no_payroll_data_single", "No payroll data found for {month} {year}: {error}").format(
                    month=month_display, year=year, error=payroll_data1.get("error", t.get("unknown_error", "Unknown error"))
                )
            )
        if "error" in payroll_data2:
            error_msg.append(
                t.get("no_payroll_data_single", "No payroll data found for {month} {year}: {error}").format(
                    month=month2_display, year=year2, error=payroll_data2.get("error", t.get("unknown_error", "Unknown error"))
                )
            )
        error_message = "\n".join(error_msg) + "\n" + t.get("try_different_months", "Please try different months or contact support if the issue persists.")
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    table_data = get_comparison_table_data(payroll_data1, payroll_data2, month, month2, language)
    state1 = dict(state)
    state1["month"] = month
    state1["year"] = year
    payslip_result1 = payslip_retrieval(state1)
    pdf_widget1 = payslip_result1.get("widget")

    state2 = dict(state)
    state2["month"] = month2
    state2["year"] = year2
    payslip_result2 = payslip_retrieval(state2)
    pdf_widget2 = payslip_result2.get("widget")

    combined_widget = {
        "widget": {
            "table_widget": {"widget": table_data},
            "pdf_widgets": [pdf_widget1, pdf_widget2]
        }
    }

    month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
    month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
    success_message = t.get("comparison_payslip_ready", "Your salary breakdown comparison for {month} {year} and {month2} {year2} is ready.").format(
        month=month_display, year=year, month2=month2_display, year2=year2
    )

    return {
        "messages": state["messages"] + [AIMessage(content=success_message)],
        "action": None,
        "widget": combined_widget,
        "show_table": False,
        "show_graph": False,
        "payslip_data_url": None,
        "exclude_rows": None,
        "compare_months": None,
        "month2": None,
        "year2": None,
        "loading_message": None
    }
    
@traceable
def compare_payroll_graph(state: State):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}

    month = state.get("month")
    year = state.get("year", str(datetime.now().year))
    month2 = state.get("month2")
    year2 = state.get("year2", year)
    field = state.get("field", "net_pay")
    company_id = state.get("company_id")
    employee_id = state.get("employee_id")
    language = state.get("language", "en")

    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_query = user_messages[-1].content.lower() if user_messages else ""
    current_date = datetime.now()

    if month and month.strip().startswith("<") and month.strip().endswith(">"):
        month = None
    if month2 and month2.strip().startswith("<") and month2.strip().endswith(">"):
        month2 = None

    if not month:
        if t.get("current_month_keyword", "current month") in user_query or t.get("this_month_keyword", "this month") in user_query:
            month = current_date.strftime("%B").lower()
            year = str(current_date.year)
        elif t.get("last_month_keyword", "last month") in user_query or t.get("previous_month_keyword", "previous month") in user_query:
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month = last_month_date.strftime("%B").lower()
            year = str(last_month_date.year)
        elif t.get("next_month_keyword", "next month") in user_query:
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month = next_month_date.strftime("%B").lower()
            year = str(current_date.year)
        else:
            return {
                "messages": state["messages"] + [AIMessage(content=t.get("specify_first_month", "Please specify the first month for comparison."))],
                "action": None,
                "loading_message": None
            }

    if not month2:
        if t.get("last_month_keyword", "last month") in user_query or t.get("previous_month_keyword", "previous month") in user_query:
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month2 = last_month_date.strftime("%B").lower()
            year2 = str(last_month_date.year)
        elif t.get("next_month_keyword", "next month") in user_query:
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month2 = next_month_date.strftime("%B").lower()
            year2 = str(current_date.year)
        elif t.get("current_month_keyword", "current month") in user_query or t.get("this_month_keyword", "this month") in user_query:
            month2 = current_date.strftime("%B").lower()
            year2 = str(current_date.year)
        else:
            return {
                "messages": state["messages"] + [AIMessage(content=t.get("specify_second_month", "Please specify the second month for comparison."))],
                "action": None,
                "loading_message": None
            }

    try:
        start_date1, end_date1 = get_payroll_period(month, year)
        payroll_data1 = fetch_employee_payroll_data(company_id, employee_id, start_date1, end_date1, token=state["token"], language=language)
        payroll_data1["month"] = month
        payroll_data1["year"] = year
    except ValueError as e:
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        error_message = t.get("payroll_error", "Error for {month} {year}: {error}").format(
            month=month_display, year=year, error=str(e)
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    try:
        start_date2, end_date2 = get_payroll_period(month2, year2)
        payroll_data2 = fetch_employee_payroll_data(company_id, employee_id, start_date2, end_date2, token=state["token"], language=language)
        payroll_data2["month"] = month2
        payroll_data2["year"] = year2
    except ValueError as e:
        month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
        error_message = t.get("payroll_error", "Error for {month} {year}: {error}").format(
            month=month2_display, year=year2, error=str(e)
        )
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    if "error" in payroll_data1 or "error" in payroll_data2:
        error_msg = []
        month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
        month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
        if "error" in payroll_data1:
            error_msg.append(
                t.get("no_payroll_data_single", "No payroll data found for {month} {year}: {error}").format(
                    month=month_display, year=year, error=payroll_data1.get("error", t.get("unknown_error", "Unknown error"))
                )
            )
        if "error" in payroll_data2:
            error_msg.append(
                t.get("no_payroll_data_single", "No payroll data found for {month} {year}: {error}").format(
                    month=month2_display, year=year2, error=payroll_data2.get("error", t.get("unknown_error", "Unknown error"))
                )
            )
        error_message = "\n".join(error_msg) + "\n" + t.get("try_different_months", "Please try different months or contact support if the issue persists.")
        return {
            "messages": state["messages"] + [AIMessage(content=error_message)],
            "action": None,
            "loading_message": None
        }

    graph_data = get_comparison_graph_data(payroll_data1, payroll_data2, month, month2, field, language)

    state1 = dict(state)
    state1["month"] = month
    state1["year"] = year
    payslip_result1 = payslip_retrieval(state1)
    pdf_widget1 = payslip_result1.get("widget")

    state2 = dict(state)
    state2["month"] = month2
    state2["year"] = year2
    payslip_result2 = payslip_retrieval(state2)
    pdf_widget2 = payslip_result2.get("widget")

    combined_widget = {
        "widget": {
            "graph_widget": graph_data,
            "pdf_widgets": [pdf_widget1, pdf_widget2]
        }
    }

    field_mappings = t.get("field_mappings", {})
    field_name = field_mappings.get(field, {}).get("label", t.get("custom_field_label", "{field} ({currency})").format(
        field=field.capitalize(), currency=t.get("currency_label", "SAR" if language == "en" else "ريال سعودي")
    ))
    if "{currency}" in field_name:
        field_name = field_name.format(currency=t.get("currency_label", "SAR" if language == "en" else "ريال سعودي"))

    month_display = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
    month2_display = t["months"].get(month2.lower(), month2.capitalize()) if language == "ar" else month2.capitalize()
    success_message = t.get("comparison_graph_ready", "Your {field_name} comparison graph for {month} {year} and {month2} {year2} is ready.").format(
        field_name=field_name.lower(), month=month_display, year=year, month2=month2_display, year2=year2
    )

    return {
        "messages": state["messages"] + [AIMessage(content=success_message)],
        "action": None,
        "widget": combined_widget,
        "show_table": False,
        "show_graph": False,
        "payslip_data_url": None,
        "exclude_rows": None,
        "compare_months": None,
        "month2": None,
        "year2": None,
        "loading_message": None
    }
    
@traceable
def payroll_out_of_scope(state: State):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"]}

    last_user_message = state["messages"][-1].content
    language = state.get("language", "en")
    
    prompt = t.get("out_of_scope_prompt", """
The user asked something that doesn’t fit the expected payroll visualization requests (e.g., detailed breakdown table, modified table, or comparison as table/graph).

*Instructions:*
- Respond in {language_name} (language code: {language}).
- Politely explain that you can only assist with payroll tables or graphs.
- Suggest they clarify their request with examples (e.g., '{example_request1}' or '{example_request2}').
- Keep it very short, clear, and friendly.

User's query: "{user_query}"
""").format(
        language_name="English" if language == "en" else "Arabic",
        language=language,
        example_request1=t.get("example_request1", "show July 2025 breakdown"),
        example_request2=t.get("example_request2", "compare August and September"),
        user_query=last_user_message
    )
    
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": state["messages"] + [AIMessage(content=response.content)],
            "action": None,
            "month": None,
            "year": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }
    except Exception as e:
        logger.error(f"Error in payroll_out_of_scope: {e}")
        fallback_message = t.get("out_of_scope_fallback", 
            "Sorry, I can only help with payroll tables or graphs. Please clarify your request (e.g., '{example_request1}' or '{example_request2}')!"
        ).format(
            example_request1=t.get("example_request1", "show July 2025 breakdown"),
            example_request2=t.get("example_request2", "compare August and September")
        )
        return {
            "messages": state["messages"] + [AIMessage(content=fallback_message)],
            "action": None,
            "month": None,
            "year": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

def route_payroll_action(state: State) -> str:
    valid_actions = [
        "display_payroll_table",
        "modify_payroll_table",
        "compare_payroll_table",
        "compare_payroll_graph",
        "display_salary_structure",
        "payroll_out_of_scope"
    ]
    action = state.get("action")
    logger.info(f"[route_payroll_action] Action: {action}")

    if action in valid_actions:
        return action
    else:
        logger.warning(f"[route_payroll_action] Unexpected action '{action}', defaulting to 'payroll_out_of_scope'")
        return "payroll_out_of_scope"

def route_payroll_router(state: State) -> str:
    expected_action = "payroll_router"
    action = state.get("action")
    logger.info(f"[route_payroll_router] Action: {action}")

    if action == expected_action:
        return "payroll_router"
    else:
        logger.warning(f"[route_payroll_router] Unexpected action '{action}', defaulting to 'payroll_out_of_scope'")
        return "payroll_out_of_scope"



