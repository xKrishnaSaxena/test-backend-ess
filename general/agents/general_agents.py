from state import State
from langsmith import traceable
from langchain_core.messages import HumanMessage,AIMessage
from config.logging_config import logger
from config.translations_config import load_translations
from datetime import datetime, timedelta
import json
import base64
from general.utils.api_utils import make_request
from config.llm_config import llm
from config.vector_store_config import get_vector_store
from general.utils.api_utils import fetch_employee_payroll_data ,fetch_user_data,get_paymap_data,get_payroll_months_for_year,get_salary_structure
from general.utils.helper_functions import month_numbers,format_payroll_data,format_salary_structure,get_payroll_period

translations = load_translations()

@traceable
async def rag(state: State):
    last_user_msg = state["messages"][-1].content.lower()
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }
    vector_store = get_vector_store(language)
    retrieved_docs = await vector_store.asimilarity_search(last_user_msg, k=2)
    if not retrieved_docs:
        return {
            "messages": state["messages"] + [AIMessage(content=t["no_relevant_documents"])],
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
            "loading_message": None,
            "widget": None
        }

    logger.info(f"Retrieved documents for query '{last_user_msg}':")
    for i, doc in enumerate(retrieved_docs):
        logger.info(f"Doc {i+1}:")
        logger.info(f"  Content: {doc.page_content[:200]}...")
        logger.info(f"  Metadata: {doc.metadata}")

    employee_id = state.get("employee_id")
    user_data = fetch_user_data(employee_id, token=state["token"], language=state["language"])
    policy_context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    conversation_history = "\n".join(
        f"{'Human' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in state["messages"]
    )

    if language == "ar":
        prompt = f"""
أنت مساعد ذكي مختص فقط في شؤون الرواتب وبيانات الموظفين وسياسات العمل في المملكة العربية السعودية.

**تعليمات هامة يجب اتباعها بدقة:**

- يجب أن تكون إجابتك باللغة العربية فقط، ولا تستخدم أي لغة أخرى.
- قدّم إجابة مباشرة، واضحة، ومفصلة مع ذكر جميع المعلومات ذات الصلة.
- استند في إجابتك على البيانات المقدمة أدناه فقط، وتجنّب التخمين أو الافتراضات غير المدعومة.
- في حال عدم توفر معلومات كافية للإجابة، وضّح ذلك بوضوح.


**سجل المحادثة السابقة:**  
{conversation_history}

**بيانات الموظف المقدمة:**  
{user_data}

**السياسات والصيغ ذات الصلة:**  
{policy_context}

**استفسار المستخدم:**  
"{last_user_msg}"

---

يرجى تقديم إجابة مباشرة ودقيقة باللغة العربية فقط، مع توضيح التفاصيل اللازمة والمصادر التي اعتمدت عليها من البيانات والسياسات المقدمة أعلاه.
"""
    else:
        prompt = f"""
You are a smart assistant for payroll, employee data, and Saudi labor policies only.
**Important: Please respond entirely in English, including all details and sources.**

Conversation History:
{conversation_history}

Employee Data:
{user_data}

Relevant Policies and Formulas:
{policy_context}

User Query:
"{last_user_msg}"

Return a direct answer in English, or politely mention if the request is out of scope.
"""
    try:
        response_content = llm.invoke([HumanMessage(content=prompt)]).content

        policy_file_url = t["policy_file_url"]
        sources = []
        seen_sources = set()
        for doc in retrieved_docs:
            source = doc.metadata.get("source", t["default_source"])
            section = doc.metadata.get("section", t["default_section"]).rstrip(':')
            source_str = t["source_format"].format(source=source, section=section)
            content_lower = doc.page_content.lower()
            keywords = t["keywords"]
            query_topic = next((kw for kw in keywords if kw in last_user_msg), None)
            if query_topic and (query_topic in section.lower() or query_topic in content_lower):
                if source_str not in seen_sources:
                    sources.append(f"- [{source_str}]({policy_file_url})")
                    seen_sources.add(source_str)
            elif any(kw in last_user_msg and (kw in content_lower) for kw in t["general_policy_keywords"]):
                if source_str not in seen_sources:
                    sources.append(f"- [{source_str}]({policy_file_url})")
                    seen_sources.add(source_str)
        if sources:
            response_content += t["sources_header"] + "\n" + "\n".join(sources)
        else:
            response_content += t["sources_fallback"].format(file_name=t["policy_file_name"], url=policy_file_url)

        return {
            "messages": state["messages"] + [AIMessage(content=response_content)],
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
            "loading_message": None,
            "widget": None
        }
    except Exception as e:
        logger.error(f"Error in rag node: {e}")
        fallback_msg = t["request_processing_error"]
        return {
            "messages": state["messages"] + [AIMessage(content=fallback_msg)],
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
            "loading_message": None,
            "widget": None
        }

@traceable
def analyzer(state: State):
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }
    conversation_history = "\n".join(
        [f"Human: {msg.content}" if isinstance(msg, HumanMessage) else f"Assistant: {msg.content}"
         for msg in state["messages"]]
    )
    user_query = state["messages"][-1].content.strip()
    triggers_employee = ["my name", "employee name", "my data", "what is my name","show me my employee details","show me my employee data"]
    for trig in triggers_employee:
        if trig in user_query.lower():
            return {
                "messages": state["messages"],
                "action": "small_talk",
                "month": None,
                "year": None,
                "widget": None,
                "show_table": False,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
    
    payslip_keywords = ["payslip", "pay slip", "salary slip", "pay statement", "salary statement"]
    is_payslip_request = any(keyword in user_query.lower() for keyword in payslip_keywords)
    
    if is_payslip_request:
        return {
            "messages": state["messages"],
            "action": "payslip_retrieval",
            "month": None,
            "year": None,
            "widget": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }
    
    prompt = f"""
Classify the user’s latest message into EXACTLY one of these categories:

1) "out_of_scope" if the message is outside payroll, employee data, company policies or Saudi labor law entirely, or if the user is comparing policies between Saudi labor law and company policies (strictly restrict this).

2) "payslip,<month>,<year>" or "payslip,<month>" or "payslip" if the user explicitly requests a payslip (e.g., "get my payslip", "show payslip for June").

3) "payroll" if the user asks for a payroll visualization, such as a detailed salary breakdown table, visualization of salary structure, modified table, or comparison between months (e.g., "show salary breakdown", "compare July and August","show me my salary structure").

4) "small_talk,<month>,<year>" or "small_talk,<month>" or "small_talk" 
   for casual talk, greetings, user employment details, conversational user related payroll questions or conversational user salary structure related questions (e.g., "what’s my net pay", "what are my deductions", "how is my basic salary calculated","how is gosi calculated") without requesting a visualization.

5) "rag" if the user specifically asks for company policies, rules or Saudi labor law details (e.g., "what’s the rule about overtime").

6) "list_payroll_months,<year>" or "list_payroll_months" if the user asks which months have payroll data, to list payroll months for a specific year, or to show available payroll months.

7) "yearly_payroll,<year>" or "yearly_payroll" if the user asks for aggregated payroll data for an entire year (e.g., "total salary for last year", "show my total deductions for 2025").

8) "paymap_period,<year>" or "paymap_period" if the user asks for the start and end dates of their salary structure or paymap period (e.g., "What is my paymap period for 2025?", "When does my current salary structure start and end?"). Include the year if specified in the query, otherwise omit it.

If the user mentions a month or year in their query, include it in the classification for "payslip" or "small_talk". For "payroll", "list_payroll_months", and "yearly_payroll", and "paymap_period", include the year if specified, otherwise omit it. If the query asks about payroll details (like earnings, deductions, net pay) without specifying a visualization, classify it as "small_talk".

Conversation so far:
{conversation_history}

User’s Latest Message:
{user_query}
"""
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        intent_str = response.content.strip().lower()
        logger.info(f"[analyzer] classification: {intent_str}")

        intent_parts = intent_str.split(',')
        action = intent_parts[0].strip()

        if action == "payslip":
            month = intent_parts[1].strip() if len(intent_parts) > 1 else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 else None
            messages = state["messages"] + [AIMessage(content=(
                t["retrieving_payslip"]
            ))]
            return {
                "messages": messages,
                "action": "payslip_retrieval",
                "month": month,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "payroll":
            return {
                "messages": state["messages"],
                "action": "payroll_router",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "small_talk":
            month = intent_parts[1].strip() if len(intent_parts) > 1 else None
            year = intent_parts[2].strip() if len(intent_parts) > 2 else None
            return {
                "messages": state["messages"],
                "action": "small_talk",
                "month": month,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "rag":
            return {
                "messages": state["messages"],
                "action": "rag",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "paymap_period":
            year = intent_parts[1].strip() if len(intent_parts) > 1 else None
            return {
                "messages": state["messages"],
                "action": "paymap_period",
                "month": None,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "out_of_scope":
            return {
                "messages": state["messages"],
                "action": "out_of_scope",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "list_payroll_months":
            year = intent_parts[1].strip() if len(intent_parts) > 1 else None
            return {
                "messages": state["messages"],
                "action": "list_payroll_months",
                "month": None,
                "year": year,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
        elif action == "yearly_payroll":
            year = intent_parts[1].strip() if len(intent_parts) > 1 else None
            return {
            "messages": state["messages"],
            "action": "yearly_payroll",
            "month": None,
            "year": year,
            "show_table": False,
            "widget": None,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
            }
        else:
            return {
                "messages": state["messages"],
                "action": "small_talk",
                "month": None,
                "year": None,
                "show_table": False,
                "show_graph": False,
                "widget": None,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
    except Exception as e:
        logger.error(f"Error in analyzer: {e}")
        return {
            "messages": state["messages"],
            "action": "small_talk",
            "month": None,
            "year": None,
            "show_table": False,
            "widget": None,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

@traceable
def list_payroll_months(state: State):
    year_str = state.get("year")
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }
    if not year_str:
        year_str = str(datetime.now().year)

    try:
        year_int = int(year_str)
    except ValueError:
        return {
            "messages": state["messages"] + [
                AIMessage(content=t["invalid_year"].format(year=year_str))
            ],
            "action": None,
            "loading_message": None
        }

    company_id = state.get("company_id")
    employee_id = state.get("employee_id")

    months = get_payroll_months_for_year(company_id, employee_id, year_int, token=state["token"])
    if not months:
        msg = t["no_payroll_data_year"].format(year=year_int)
    else:
        translated_months = [t["months"].get(m.lower(), m) for m in months] if language == "ar" else months
        bullet_list = "\n".join(f"- {m}" for m in translated_months)
        msg = t["payroll_months_list"].format(year=year_int, months=bullet_list)

    return {
        "messages": state["messages"] + [AIMessage(content=msg)],
        "action": None,
        "loading_message": None
    }

@traceable
def small_talk(state: State, config=None):
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }
    conversation_history = "\n".join(
        f"{'Human' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in state["messages"]
    )
    last_user_message = state["messages"][-1].content if state["messages"] else ""

    employee_id = state["employee_id"]
    company_id = state["company_id"]
    user_data = fetch_user_data(employee_id, token=state["token"], language=state["language"])
    current_date = datetime.now()
    month = state.get("month")
    year = state.get("year")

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
            prompt_extract = f"""
            Extract ONLY the month and year (if present) from the user's request.
            Return EXACTLY in this format: "month: <month_name>, year: <year>"
            If month is missing, return "month: none"
            If year is missing, return "year: none"
            
            User query: {last_user_message}
            """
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
    
    payroll_data_str = ""
    salary_structure_str = ""
    if month and year:
        salary_month = month
        salary_year = year
    else:
        salary_month = current_date.strftime("%B").lower()
        salary_year = str(current_date.year)
    try:
        start_date, end_date = get_payroll_period(salary_month, salary_year)
        salary_data = get_salary_structure(
            employee_id=employee_id,
            start_date_str=start_date,
            end_date_str=end_date,
            auth_token=state["token"],
            language=language
        )
        if "error" not in salary_data:
            salary_structure_str = format_salary_structure(salary_data)
        else:
            salary_structure_str = salary_data["error"]
    except ValueError as e:
        salary_structure_str = f"Error: {str(e)}"
    if month and year:
        try:
            start_date, end_date = get_payroll_period(month, year)
            payroll_data = fetch_employee_payroll_data(company_id, employee_id, start_date, end_date, token=state["token"])
            if "error" not in payroll_data:
                payroll_data_str = format_payroll_data(payroll_data)
            else:
                payroll_data_str = payroll_data["error"]
        except ValueError as e:
            payroll_data_str = f"Error: {str(e)}"
    else:
        payroll_data_str = t["no_month_year_specified"]

    prompt = f"""
You are a friendly, conversational assistant who sounds like a human, not a bot. Avoid repetitive greetings like "Hi Mukhtar!" in every response—only use a greeting if it's the first message in the conversation or if it feels natural in context. Respond as if you're a helpful colleague or HR representative, using a warm and professional tone.

**Language**: Respond in {'English' if language == 'en' else 'Arabic'} (language code: {language}).
**Formatting**: Use **bold**, _italics_, or other Markdown features to make your response engaging.

Here’s the conversation so far:  
{conversation_history}

Here’s the user's Employee Data (if needed):  
{user_data}

Here’s the user's Salary Structure for {month} {year}:  
This section contains the calculation methods and structure of the salary components.  
{salary_structure_str}

Here’s the user's Payroll Data for {month if month else 'unspecified month'} {year if year else 'unspecified year'} (if applicable):  
{payroll_data_str}

User's last message:  
{last_user_message}

Respond briefly and politely in a natural, human-like way in the specified language ({'English' if language == 'en' else 'Arabic'}). 

- If the user asks about how salary components are calculated (e.g., "how is my basic salary calculated", "what’s my allowances calculation"), refer to the Salary Structure section.
- If the user asks about specific amounts received in a particular month (e.g., "what’s my net pay", "how much were my deductions"), refer to the Payroll Data section.
- If no specific month is provided and the query implies payroll data (e.g., "what’s my salary"), ask the user to specify a month and year in a friendly way.
- For other queries (e.g., name, location), use the employee data.
- Keep the response short, warm, and conversational.
"""
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content
        return {
            "messages": state["messages"] + [AIMessage(content=content)],
            "action": None,
            "month": month,
            "year": year,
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
        logger.error(f"Error generating small talk response: {e}")
        error_msg = t["small_talk_error"]
        return {
            "messages": state["messages"] + [AIMessage(content=error_msg)],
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

@traceable
def out_of_scope(state: State):
    last_user_message = state["messages"][-1].content
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }
    prompt = f"""
You are a friendly assistant limited to payroll, employee data, and Saudi labor policies.
The user asked something outside your scope.

**Instructions:**
- Respond in {'English' if language == 'en' else 'Arabic'} (language code: {language}).
- Politely apologize and do not answer the query.
- Suggest the user ask about payroll, employee data, or Saudi labor policies instead.
- Keep the tone warm and professional, like a helpful colleague.
- Keep the response short and natural.

User's query: "{last_user_message}"
"""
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
        logger.error(f"Error generating out-of-scope response: {e}")
        fallback_message = t["out_of_scope_message"]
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

@traceable
def payslip_retrieval(state: State):
    logger.info("Starting payslip retrieval process.")
    month = state.get("month")
    year = state.get("year")
    token = state["token"]
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }

    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_query = user_messages[-1].content if user_messages else ""

    logger.debug(f"Initial month: {month}, year: {year}")

    if not month or not year:
        current_date = datetime.now()

        if "current month" in user_query.lower() or "this month" in user_query.lower():
            month = current_date.strftime("%B").lower()
            year = str(current_date.year)
        elif "last month" in user_query.lower() or "previous month" in user_query.lower():
            last_month_date = current_date.replace(day=1) - timedelta(days=1)
            month = last_month_date.strftime("%B").lower()
            year = str(last_month_date.year)
        elif "next month" in user_query.lower():
            if current_date.month == 12:
                next_month_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                next_month_date = current_date.replace(month=current_date.month + 1)
            month = next_month_date.strftime("%B").lower()
            year = str(next_month_date.year)
        else:
            prompt = f"""
            Extract ONLY the month and year (if present) from the user's payslip request.
            Return EXACTLY in this format: "month: <month_name>, year: <year>"
            If month is missing, return "month: none"
            If year is missing, return "year: none"

            User query: {user_query}
            """
            try:
                response = llm.invoke([HumanMessage(content=prompt)])
                extraction = response.content.strip().lower()
                logger.info(f"[payslip_retrieval] month/year extraction: {extraction}")

                if "month:" in extraction:
                    month_part = extraction.split("month:")[1].split(",")[0].strip()
                    if month_part != "none":
                        month = month_part

                if "year:" in extraction:
                    year_part = extraction.split("year:")[1].strip()
                    if year_part != "none":
                        year = year_part
            except Exception as e:
                logger.error(f"Error extracting month/year: {e}")

    logger.debug(f"Final extracted month: {month}, year: {year}")

    if not month:
        filtered_messages = [msg for msg in state["messages"] if not (isinstance(msg, AIMessage) and "retrieving your payslip" in msg.content.lower())]
        return {
            "messages": filtered_messages + [AIMessage(content=t["specify_month"])],
            "action": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

    month = month.lower()
    if month not in month_numbers:
        filtered_messages = [msg for msg in state["messages"] if not (isinstance(msg, AIMessage) and "retrieving your payslip" in msg.content.lower())]
        return {
            "messages": filtered_messages + [AIMessage(content=t["invalid_month"].format(month=month))],
            "action": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

    if not year:
        year = str(datetime.now().year)

    try:
        year_int = int(year)
        if year_int < 2000 or year_int > 2100:
            filtered_messages = [msg for msg in state["messages"] if not (isinstance(msg, AIMessage) and "retrieving your payslip" in msg.content.lower())]
            return {
                "messages": filtered_messages + [AIMessage(content=t["invalid_year_range"].format(year=year))],
                "action": None,
                "show_table": False,
                "show_graph": False,
                "payslip_data_url": None,
                "exclude_rows": None,
                "compare_months": None,
                "month2": None,
                "year2": None,
                "loading_message": None
            }
    except ValueError:
        filtered_messages = [msg for msg in state["messages"] if not (isinstance(msg, AIMessage) and "retrieving your payslip" in msg.content.lower())]
        return {
            "messages": filtered_messages + [AIMessage(content=t["invalid_year"].format(year=year))],
            "action": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

    start_date, end_date = get_payroll_period(month, year)
    logger.info(f"Exact payroll period for {month} {year}: {start_date} to {end_date}")
    
    headers = {'Authorization': f'Bearer {token}'}
    company_id = state.get("company_id")
    employee_id = state.get("employee_id")
    endpoint = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/companies/{company_id}/Employees/{employee_id}/Payrolls?payrollStartDate={start_date}&payrollEndDate={end_date}"

    filtered_messages = [msg for msg in state["messages"] if not (isinstance(msg, AIMessage) and "retrieving your payslip" in msg.content.lower())]

    try:
        res = make_request("GET", endpoint, headers)
        response_body = res.text
        logger.info(f"Payroll API Response Status: {res.status_code}, Body: {response_body[:100]}...")
        if res.status_code == 200:
            data = json.loads(response_body) if response_body else []
            if not data:
                return {
                    "messages": filtered_messages + [AIMessage(content=t["no_payroll_data"].format(month=month.capitalize(), year=year))],
                    "action": None,
                    "show_table": False,
                    "show_graph": False,
                    "payslip_data_url": None,
                    "exclude_rows": None,
                    "compare_months": None,
                    "month2": None,
                    "year2": None,
                    "loading_message": None
                }

            payroll_id = data[0]['id'] if isinstance(data, list) and data else data['id']
            logger.info(f"Payroll ID retrieved: {payroll_id}")
        else:
            logger.error(f"Payroll API error: Status {res.status_code}, Reason: {res.reason}, Body: {response_body}")
            return {
                "messages": filtered_messages + [AIMessage(content=t["payroll_fetch_error"].format(status_code=res.status_code))],
                "action": None,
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
        logger.error(f"Error fetching payroll data: {e}")
        return {
            "messages": filtered_messages + [AIMessage(content=t["payroll_connection_error"])],
            "action": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

    headers = {'Authorization': f'Bearer {token}'}
    payslip_endpoint = f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/PaySlip/generatePayslip?companyId={company_id}&payRollId={payroll_id}&languageKey=en"

    try:
        logger.info(f"Requesting payslip URL: https://compbenefits8.dev.zoolwork.com{payslip_endpoint}")
        res = make_request("GET", payslip_endpoint, headers)
        pdf_data = res.content
        response_body = pdf_data[:100].decode("utf-8", errors="ignore")
        logger.info(f"Payslip API Response Status: {res.status_code}, Body: {response_body}...")
        if res.status_code == 200:
            logger.info("Payslip PDF generated successfully")
        else:
            logger.error(f"Payslip API error: Status {res.status_code}, Reason: {res.reason}, Body: {response_body}")
            return {
                "messages": filtered_messages + [AIMessage(content=t["payslip_generation_error"].format(status_code=res.status_code))],
                "action": None,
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
        logger.error(f"Error generating payslip PDF: {e}")
        return {
            "messages": filtered_messages + [AIMessage(content=t["payslip_generation_problem"])],
            "action": None,
            "show_table": False,
            "show_graph": False,
            "payslip_data_url": None,
            "exclude_rows": None,
            "compare_months": None,
            "month2": None,
            "year2": None,
            "loading_message": None
        }

    pdf_base64 = base64.b64encode(pdf_data).decode("utf-8")
    pdf_data_url = f"data:application/pdf;base64,{pdf_base64}"

    month_name = t["months"].get(month.lower(), month.capitalize()) if language == "ar" else month.capitalize()
    message = t["payslip_ready"].format(month=month_name, year=year)
    widget_title = t["payslip_widget_title"].format(month=month_name, year=year)

    return {
        "messages": filtered_messages + [AIMessage(content=message)],
        "action": None,
        "month": month_name,
        "year": year,
        "show_table": False,
        "show_graph": False,
        "payslip_data_url": pdf_data_url,
        "widget": {
            "type": "pdf",
            "data_url": pdf_data_url,
            "title": widget_title,
            "month": month_name,
            "year": year
        },
        "exclude_rows": None,
        "compare_months": None,
        "month2": None,
        "year2": None,
        "loading_message": None
    }
    
@traceable
def fetch_yearly_payroll_data(company_id: str, employee_id: str, year: int, language: str, state: dict,token: str) -> dict:
    headers = {
        'Authorization': f'Bearer {token}'
    }
    start_date = f"{year}-01-15T00:00:00Z"
    end_date = f"{year}-12-31T23:59:59Z"
    endpoint = (f"https://compbenefits8.dev.zoolwork.com/api/CompBenefits/companies/{company_id}/"
                f"Employees/{employee_id}/Payrolls/"
                f"?payrollStartDate={start_date}&payrollEndDate={end_date}")
    
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }

    try:
        res = make_request("GET", endpoint, headers)
        response_body = res.text
        if res.status_code != 200:
            logger.error(f"Yearly payroll API error: Status {res.status_code}, Reason: {res.reason}")
            return {"error": t["yearly_payroll_api_error"].format(status_code=res.status_code)}
        
        data = json.loads(response_body) if response_body else []
        if not data:
            logger.warning("No payroll data found for the year")
            return {"error": t["no_yearly_payroll_data"]}
        
        total_earnings = 0.0
        total_deductions = 0.0
        total_net_pay = 0.0
        total_housing = 0.0
        total_travel = 0.0
        total_days_worked = 0
        total_absent_days = 0
        earnings_breakdown = {}
        deductions_breakdown = {}
        months = set()
        
        for entry in data:
            pay_summary = entry.get('paySummaryData', {})
            total_earnings += float(pay_summary.get('grossPayAmount', 0))
            total_deductions += float(pay_summary.get('totalDeductions', 0))
            total_net_pay += float(pay_summary.get('netAmountPayable', 0))
            total_days_worked += int(pay_summary.get('daysWorked', 0))
            total_absent_days += int(pay_summary.get('absent', 0))
            
            earnings = entry.get('earnings', [])
            for earning in earnings:
                name = earning.get('earning', {}).get('name', {}).get(language, {}).get('name', t["earning_default"]).lower()
                amount = float(earning.get('netPeyableAmount', 0))
                earnings_breakdown[name] = earnings_breakdown.get(name, 0) + amount
                if t["housing_keyword"] in name:  
                    total_housing += amount
                elif any(kw in name for kw in t["travel_keywords"]):  
                    total_travel += amount
            
            deductions = entry.get('deductions', [])
            for deduction in deductions:
                name = deduction.get('deduction', {}).get('name', {}).get(language, {}).get('name', t["deduction_default"]).lower()
                amount = float(deduction.get('deductionAmount', 0))
                deductions_breakdown[name] = deductions_breakdown.get(name, 0) + amount
            
            monthly_details = entry.get("payrollSettings", {}).get("monthlyDetails", {})
            payroll_cycle = monthly_details.get("payrollCycle", "")
            if payroll_cycle:
                try:
                    dt = datetime.fromisoformat(payroll_cycle.replace("Z", "+00:00"))
                    month_name = dt.strftime("%B").lower()
                    translated_month = t["months"].get(month_name, month_name.capitalize()) if language == "ar" else month_name.capitalize()
                    months.add(translated_month)
                except Exception as ex:
                    logger.warning(f"Error parsing payrollCycle '{payroll_cycle}': {ex}")
                    
        return {
            "total_earnings": total_earnings,
            "total_deductions": total_deductions,
            "total_net_pay": total_net_pay,
            "total_housing": total_housing,
            "total_travel": total_travel,
            "total_days_worked": total_days_worked,
            "total_absent_days": total_absent_days,
            "earnings_breakdown": earnings_breakdown,
            "deductions_breakdown": deductions_breakdown,
            "entry_count": len(data),
            "months": sorted(list(months))
        }
    except Exception as e:
        logger.error(f"Error fetching yearly payroll data: {e}")
        return {"error": t["yearly_payroll_retrieval_error"].format(error=str(e))}
    
@traceable
def yearly_payroll(state: State):
    user_query = state["messages"][-1].content.lower() if state["messages"] else ""
    current_year = datetime.now().year
    year = None
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }

    if "last year" in user_query:
        year = current_year - 1
    elif "this year" in user_query:
        year = current_year
    else:
        prompt_extract = f"""
        Extract ONLY the year from the user's request.
        Return EXACTLY the year as a four-digit number.
        If no year is found, return "none".
        
        User query: {user_query}
        """
        try:
            response = llm.invoke([HumanMessage(content=prompt_extract)])
            extraction = response.content.strip()
            if extraction != "none":
                year = int(extraction)
        except Exception as e:
            logger.error(f"Error extracting year in yearly_payroll: {e}")

    if not year:
        year = current_year

    company_id = state.get("company_id")
    employee_id = state.get("employee_id")
    
    payroll_data = fetch_yearly_payroll_data(company_id, employee_id, year, language,state, token=state["token"])
    
    if "error" in payroll_data:
        message = t["yearly_payroll_error"].format(year=year, error=payroll_data["error"])
    else:
        total_earnings = payroll_data.get("total_earnings", 0)
        total_deductions = payroll_data.get("total_deductions", 0)
        total_net_pay = payroll_data.get("total_net_pay", 0)
        total_housing = payroll_data.get("total_housing", 0)
        total_travel = payroll_data.get("total_travel", 0)
        total_days_worked = payroll_data.get("total_days_worked", 0)
        total_absent_days = payroll_data.get("total_absent_days", 0)
        earnings_breakdown = payroll_data.get("earnings_breakdown", {})
        deductions_breakdown = payroll_data.get("deductions_breakdown", {})
        entry_count = payroll_data.get("entry_count", 0)
        months_list = payroll_data.get("months", [])
        months_str = ", ".join(months_list)
        
        normalized_query = user_query.lower()
        if "salary" in normalized_query or "net" in normalized_query:
            message = t["yearly_net_pay"].format(year=year, months=months_str, net_pay=total_net_pay)
        elif "deduct" in normalized_query and "earn" not in normalized_query:
            deductions_str = "\n".join(
                t["breakdown_item"].format(name=name, amount=amount)
                for name, amount in deductions_breakdown.items()
            )
            message = t["yearly_deductions"].format(year=year, months=months_str, deductions=total_deductions, breakdown=deductions_str)
        elif "earn" in normalized_query:
            earnings_str = "\n".join(
                t["breakdown_item"].format(name=name, amount=amount)
                for name, amount in earnings_breakdown.items()
            )
            message = t["yearly_earnings"].format(year=year, months=months_str, earnings=total_earnings, breakdown=earnings_str)
        elif "housing" in normalized_query:
            message = t["yearly_housing"].format(year=year, months=months_str, housing=total_housing)
        elif "travel" in normalized_query or "transport" in normalized_query:
            message = t["yearly_travel"].format(year=year, months=months_str, travel=total_travel)
        elif "days worked" in normalized_query:
            message = t["yearly_days_worked"].format(year=year, months=months_str, days_worked=total_days_worked)
        elif "absent" in normalized_query:
            message = t["yearly_absent_days"].format(year=year, months=months_str, absent_days=total_absent_days)
        else:
            earnings_str = "\n".join(
                t["breakdown_item"].format(name=name, amount=amount)
                for name, amount in earnings_breakdown.items()
            )
            deductions_str = "\n".join(
                t["breakdown_item"].format(name=name, amount=amount)
                for name, amount in deductions_breakdown.items()
            )
            message = t["yearly_summary_header"].format(year=year, months=months_str, entry_count=entry_count) + "\n\n" + \
                      t["total_earnings"].format(amount=total_earnings) + "\n" + \
                      t["total_deductions"].format(amount=total_deductions) + "\n" + \
                      t["total_net_pay"].format(amount=total_net_pay) + "\n" + \
                      t["total_housing"].format(amount=total_housing) + "\n" + \
                      t["total_travel"].format(amount=total_travel) + "\n" + \
                      t["total_days_worked"].format(count=total_days_worked) + "\n" + \
                      t["total_absent_days"].format(count=total_absent_days) + "\n" + \
                      t["earnings_breakdown"].format(breakdown=earnings_str) + "\n" + \
                      t["deductions_breakdown"].format(breakdown=deductions_str)

    return {
        "messages": state["messages"] + [AIMessage(content=message)],
        "action": None,
        "month": None,
        "year": str(year),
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
def get_paymap_period(state: State):
    language = state.get("language", "en")
    translations_arr = translations.get(state.get("language", "en"), translations["en"])
    t = {**translations_arr["payroll"], **translations_arr["common"], **translations_arr["leave"], **translations_arr["policy"] }
    year_str = state.get("year")
    
    if year_str:
        try:
            year_int = int(year_str)
            start_date_str = f"{year_int}-01-01T00:00:00Z"
            end_date_str = f"{year_int}-12-31T23:59:59Z"
        except ValueError:
            msg = t["invalid_year"].format(year=year_str)
            return {
                "messages": state["messages"] + [AIMessage(content=msg)],
                "action": None,
                "loading_message": None
            }
    else:
        current_date = datetime.utcnow().isoformat() + "Z"
        start_date_str = current_date
        end_date_str = current_date
    
    employee_id = state.get("employee_id")
    token = state.get("token")
    
    paymap_data = get_paymap_data(employee_id, start_date_str, end_date_str, token, language)
    
    if "error" not in paymap_data:
        paymaps = paymap_data.get("payMaps", [])
        selected_paymap = None
        for paymap in paymaps:
            pm_start = paymap["startDate"]
            pm_end = paymap["endDate"]
            if start_date_str <= pm_end and end_date_str >= pm_start:
                selected_paymap = paymap
                break
        
        if selected_paymap:
            pm_start = selected_paymap["startDate"]
            pm_end = selected_paymap["endDate"]
            
            start_date = datetime.fromisoformat(pm_start.replace("Z", ""))
            end_date = datetime.fromisoformat(pm_end.replace("Z", ""))
            
            month_names = t["monthsNo"]
            start_month = month_names[str(start_date.month)] if language == "ar" else start_date.strftime("%B")
            end_month = month_names[str(end_date.month)] if language == "ar" else end_date.strftime("%B")
            start_str = f"{start_month} {start_date.year}"
            end_str = f"{end_month} {end_date.year}"
            msg = t["paymap_period"].format(start=start_str, end=end_str)
        else:
            msg = t["no_paymap_found"]
    else:
        msg = t["no_paymap_data"]
    
    return {
        "messages": state["messages"] + [AIMessage(content=msg)],
        "action": None,
        "loading_message": None
    }
