import json
from typing import Any, Dict, Optional, Tuple

import httpx
from fastapi import HTTPException
from tenacity import retry, stop_after_attempt, wait_exponential

from config.logging_config import logger

HOST = "taskmgmt8.dev.zoolwork.com"
_client = httpx.Client(
    base_url=f"https://{HOST}",
    timeout=5.0,
)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.5, max=4))
def _make_request(
    method: str,
    path: str,
    headers: Dict[str, str],
    body: Optional[Any] = None
) -> Tuple[int, Any]:
    """
    Retry‑wrapped HTTPX request. Returns (status_code, parsed_json_or_raw_text).
    """
    logger.info(f"→ {_client.base_url}{path}")
    logger.debug(f"  Headers: {headers!r}")
    json_body = None
    if body is not None:
        if isinstance(body, (str, bytes)):
            try:
                json_body = json.loads(body)
            except json.JSONDecodeError:
                json_body = body
        else:
            json_body = body

    resp = _client.request(method, path, headers=headers, json=json_body)
    text = resp.text
    logger.info(f"← {resp.status_code}")
    logger.debug(f"  Body: {text!r}")
    try:
        data = resp.json()
    except json.JSONDecodeError:
        data = text
    return resp.status_code, data


def fetch_task_raw(task_id: str, company_id: str, token: str) -> Dict[str, Any]:
    """
    GET /api/taskManagement/.../taskApproval/{task_id}
    Cached for up to 128 distinct (task, company) pairs.
    """
    path = f"/api/taskManagement/company/{company_id}/taskApproval/{task_id}"
    status, data = _make_request(
        "GET",
        path,
        {"Authorization": token, "Content-Type": "application/json"},
    )
    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data


def perform_workflow_action(
    task_id: str,
    company_id: str,
    workflow_action: int,
    comments: str,
    token: str
) -> Dict[str, Any]:
    """
    POST /api/taskManagement/.../approvalTask/{task_id}/taskAction
    """
    path = f"/api/taskManagement/company/{company_id}/approvalTask/{task_id}/taskAction"
    payload = {"workflowAction": workflow_action, "comments": comments}
    status, data = _make_request(
        "POST",
        path,
        {"Authorization": token, "Content-Type": "application/json"},
        json.dumps(payload),
    )
    if status >= 400:
        raise HTTPException(status_code=status, detail=data)
    return data