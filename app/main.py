import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

from . import analytics
from .chatbot import chat as agent_chat

app = FastAPI(title="Meter Activity GenAI Chatbot")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/users")
def users():
    return {"users": analytics.list_users()}


@app.get("/api/insights/{user_id}")
def insights(user_id: str):
    try:
        return {
            "usage_summary": analytics.get_usage_summary(user_id),
            "baseline_profile": analytics.learn_baseline_profile(user_id),
            "anomalies": analytics.detect_anomalies(user_id),
            "ev_activity": analytics.detect_ev_charging_events(user_id),
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    if not os.environ.get("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY is not set. Add it to your environment or .env file.",
        )
    try:
        reply = agent_chat(req.message, req.history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return ChatResponse(reply=reply)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
