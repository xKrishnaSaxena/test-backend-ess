import httpx
import json
from fastapi import HTTPException
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import Optional
from config.logging_config import logger

HOST = "taskmgmt8.dev.zoolwork.com"

_client = httpx.Client(
    base_url=f"https://{HOST}",
    timeout=5.0,
)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.5, max=4))
def make_request(method: str, path: str, headers: dict, body: Optional[str] = None):
    """
    Low‑level HTTP helper with retries, logging, and JSON parsing.
    """
    try:
        logger.info(f"Sending API request: {method} {path}")
        logger.debug(f"Request headers: {headers}")

        json_body = None
        if body is not None:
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
            parsed = resp.json()
        except json.JSONDecodeError:
            logger.error(f"Failed to parse API response as JSON: {text}")
            parsed = {}

        return status, parsed

    except httpx.RequestError as e:
        logger.error(f"API request error: {e}")
        raise HTTPException(status_code=502, detail="Upstream service unavailable")


def post_task_action(
    task_id: str,
    company_id: str,
    workflow_action: int,
    comments: str,
    token: str
) -> dict:
    """
    Perform the selected workflow action via POST.
    Raises HTTPException on 4xx/5xx.
    """
    path = (
        f"/api/taskManagement/company/{company_id}"
        f"/approvalTask/{task_id}/taskAction"
    )
    headers = {
        "Authorization": token,
        "Content-Type": "application/json",
    }
    payload = json.dumps({
        "workflowAction": workflow_action,
        "comments": comments
    })

    status, data = make_request("POST", path, headers, payload)
    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data


def get_task_approval_data(
    task_id: str,
    company_id: str,
    token: str
) -> dict:
    """
    Fetch the raw JSON for a task‑approval via GET.
    Raises HTTPException on 4xx/5xx.
    """
    path = (
        f"/api/taskManagement/company/{company_id}"
        f"/taskApproval/{task_id}"
    )
    headers = {
        "Authorization": token,
        "Content-Type": "application/json",
    }

    status, data = make_request("GET", path, headers)
    logger.debug(f"API response body: {data}")

    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data