from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
import jwt
from langchain_core.messages import HumanMessage, AIMessage
from config.logging_config import logger
from state import State

class ChatRequest(BaseModel):
    thread_id: str
    messages: list[str]
    language: str = "en"

class ChatTaskRequest(ChatRequest):
    task_id: str

class ChatResponse(BaseModel):
    messages: list[str]
    widget: Optional[Dict[str, Any]] = None
    action: Optional[str] = None

def setup_routes(app: FastAPI, graph, graph_req, graph_approv):
    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
        return JSONResponse(
            status_code=429,
            content={
                "messages": ["Too many requests, please try again later"],
                "widget": None,
                "action": None
            }
        )

    @app.post("/chat", response_model=ChatResponse)
    @app.state.limiter.limit("10/second")
    @app.state.limiter.limit("600/minute") 
    @app.state.limiter.limit("50000/day")
    async def chat(chat_req: ChatRequest, request: Request):
        try:
            logger.info(f"[chat] thread_id={chat_req.thread_id!r}, messages={chat_req.messages!r}, language={chat_req.language!r}")

            auth_header = request.headers.get("Authorization")
            if not auth_header:
                logger.warning("[chat] Missing Authorization header")
                raise HTTPException(status_code=401, detail="Authorization header missing")

            token = auth_header.split(" ")[1]
            payload = jwt.JWT().decode(message=token, key=None, do_verify=False)
            employee_id = payload["EmployeeId"]
            company_id = payload["CompanyId"]
            user_id = payload["sub"]

            config = {"configurable": {"thread_id": chat_req.thread_id}}
            latest = chat_req.messages[-1] if chat_req.messages else ""
            result = await graph.ainvoke(
                input={
                    "messages": [HumanMessage(content=latest)],
                    "token": token,
                    "employee_id": employee_id,
                    "company_id": company_id,
                    "language": chat_req.language,
                    "user_id": user_id
                },
                config=config
            )

            out = [m.content for m in result.get("messages", []) if isinstance(m, AIMessage)]
            widget = result.get("widget")
            reply = out[-1] if out else "Sorry, I have no response."

            logger.info(f"[chat] Replying with message={reply!r}, widget={widget!r}")
            return ChatResponse(messages=[reply], widget=widget, action=result.get("action"))

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("[chat] Unexpected error")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/chat-req", response_model=ChatResponse)
    @app.state.limiter.limit("10/second")
    @app.state.limiter.limit("600/minute") 
    @app.state.limiter.limit("50000/day")
    async def chat_req(chat_req: ChatTaskRequest, request: Request):
        try:
            logger.info(f"[chat-req] thread_id={chat_req.thread_id!r}, messages={chat_req.messages!r}, language={chat_req.language!r}, task_id={chat_req.task_id!r}")

            auth_header = request.headers.get("Authorization")
            if not auth_header:
                logger.warning("[chat-req] Missing Authorization header")
                raise HTTPException(status_code=401, detail="Authorization header missing")

            token = auth_header.split(" ")[1]
            payload = jwt.JWT().decode(message=token, key=None, do_verify=False)
            employee_id = payload["EmployeeId"]
            company_id = payload["CompanyId"]
            user_id = payload["sub"]

            config = {"configurable": {"thread_id": chat_req.thread_id}}
            latest = chat_req.messages[-1] if chat_req.messages else ""
            result = await graph_req.ainvoke(
                input={
                    "messages": [HumanMessage(content=latest)],
                    "token": token,
                    "employee_id": employee_id,
                    "company_id": company_id,
                    "task_id": chat_req.task_id,
                    "language": chat_req.language,
                    "user_id": user_id
                },
                config=config
            )

            out = [m.content for m in result.get("messages", []) if isinstance(m, AIMessage)]
            widget = result.get("widget")
            reply = out[-1] if out else "Sorry, I have no response."

            logger.info(f"[chat-req] Replying with message={reply!r}, widget={widget!r}")
            return ChatResponse(messages=[reply], widget=widget, action=result.get("action"))

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("[chat-req] Unexpected error")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/chat-approv", response_model=ChatResponse)
    @app.state.limiter.limit("10/second")
    @app.state.limiter.limit("600/minute") 
    @app.state.limiter.limit("50000/day")
    async def chat_approv(chat_req: ChatTaskRequest, request: Request):
        try:
            logger.info(f"[chat-approv] thread_id={chat_req.thread_id!r}, messages={chat_req.messages!r}, language={chat_req.language!r}, task_id={chat_req.task_id!r}")

            auth_header = request.headers.get("Authorization")
            if not auth_header:
                logger.warning("[chat-approv] Missing Authorization header")
                raise HTTPException(status_code=401, detail="Authorization header missing")

            token = auth_header.split(" ")[1]
            payload = jwt.JWT().decode(message=token, key=None, do_verify=False)
            employee_id = payload["EmployeeId"]
            company_id = payload["CompanyId"]
            user_id = payload["sub"]
            print(user_id)

            config = {"configurable": {"thread_id": chat_req.thread_id}}
            latest = chat_req.messages[-1] if chat_req.messages else ""
            result = await graph_approv.ainvoke(
                input={
                    "messages": [HumanMessage(content=latest)],
                    "token": token,
                    "employee_id": employee_id,
                    "company_id": company_id,
                    "task_id": chat_req.task_id,
                    "language": chat_req.language,
                    "user_id": user_id
                },
                config=config
            )

            out = [m.content for m in result.get("messages", []) if isinstance(m, AIMessage)]
            widget = result.get("widget")
            reply = out[-1] if out else "Sorry, I have no response."

            logger.info(f"[chat-approv] Replying with message={reply!r}, widget={widget!r}")
            return ChatResponse(messages=[reply], widget=widget, action=result.get("action"))

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("[chat-approv] Unexpected error")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/health")
    async def health_check():
        logger.info("Health check requested")
        return {"status": "healthy", "message": "Backend is running"}