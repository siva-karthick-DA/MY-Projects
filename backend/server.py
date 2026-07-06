from fastapi import FastAPI, APIRouter, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import bcrypt
import jwt
from pathlib import Path
from pydantic import BaseModel, Field, EmailStr, ConfigDict
from typing import List, Optional, Literal
import uuid
from datetime import datetime, timezone, timedelta, date

from emergentintegrations.llm.chat import LlmChat, UserMessage

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

JWT_SECRET = os.environ['JWT_SECRET']
JWT_ALG = os.environ.get('JWT_ALG', 'HS256')
EMERGENT_LLM_KEY = os.environ['EMERGENT_LLM_KEY']

app = FastAPI(title="Momentum API")
api_router = APIRouter(prefix="/api")
security = HTTPBearer()


# ------------------------- Helpers -------------------------
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).isoformat()


def make_token(user_id: str) -> str:
    payload = {"sub": user_id, "iat": now_utc(), "exp": now_utc() + timedelta(days=30)}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)


async def get_current_user(creds: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALG])
        user_id = payload.get("sub")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = await db.users.find_one({"id": user_id}, {"_id": 0, "password_hash": 0})
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


# ------------------------- Models -------------------------
class RegisterIn(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: str
    name: str
    email: EmailStr
    xp_balance: int = 0
    xp_earned_total: int = 0
    created_at: str


class AuthOut(BaseModel):
    token: str
    user: UserOut


class TaskIn(BaseModel):
    title: str
    description: Optional[str] = ""
    project: Optional[str] = "Inbox"
    priority: Literal["p1", "p2", "p3", "p4"] = "p3"
    difficulty: Literal["easy", "medium", "hard", "deep"] = "medium"
    estimated_minutes: Optional[int] = 30
    due_date: Optional[str] = None
    tags: List[str] = []


class TaskUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    project: Optional[str] = None
    priority: Optional[Literal["p1", "p2", "p3", "p4"]] = None
    difficulty: Optional[Literal["easy", "medium", "hard", "deep"]] = None
    estimated_minutes: Optional[int] = None
    due_date: Optional[str] = None
    tags: Optional[List[str]] = None
    status: Optional[Literal["todo", "in_progress", "done"]] = None


class HabitIn(BaseModel):
    name: str
    icon: Optional[str] = "Sparkle"
    color: Optional[str] = "#F59E0B"
    target_per_week: int = 7


class RewardRedeemIn(BaseModel):
    reward_id: str


class SessionIn(BaseModel):
    minutes: int
    focus_score: int = 80
    task_id: Optional[str] = None


class ChatIn(BaseModel):
    message: str
    session_id: Optional[str] = None


# XP formula
XP_BY_DIFFICULTY = {"easy": 10, "medium": 25, "hard": 50, "deep": 100}
PRIORITY_BONUS = {"p1": 15, "p2": 8, "p3": 3, "p4": 0}


def compute_task_xp(difficulty: str, priority: str, estimated_minutes: int = 30, on_time: bool = True) -> int:
    base = XP_BY_DIFFICULTY.get(difficulty, 25)
    bonus = PRIORITY_BONUS.get(priority, 0)
    time_bonus = max(0, (estimated_minutes // 30) * 2)
    ontime_bonus = 5 if on_time else 0
    return base + bonus + time_bonus + ontime_bonus


REWARD_CATALOG = [
    {"id": "tea", "name": "Cup of Tea", "cost": 20, "tier": "small", "icon": "Coffee", "description": "A warm cup to reset."},
    {"id": "coffee", "name": "Coffee Break", "cost": 25, "tier": "small", "icon": "Coffee", "description": "Fresh brew, 5 min pause."},
    {"id": "juice", "name": "Fresh Juice", "cost": 40, "tier": "small", "icon": "Drop", "description": "Refresh with something fruity."},
    {"id": "walk", "name": "5-min Walk", "cost": 15, "tier": "small", "icon": "PersonSimpleWalk", "description": "Move your body."},
    {"id": "snack", "name": "Favorite Snack", "cost": 30, "tier": "small", "icon": "Cookie", "description": "A small treat."},
    {"id": "youtube", "name": "YouTube Video", "cost": 60, "tier": "medium", "icon": "YoutubeLogo", "description": "One video, guilt-free."},
    {"id": "music", "name": "Music Session", "cost": 50, "tier": "medium", "icon": "MusicNote", "description": "Listen to your playlist."},
    {"id": "break20", "name": "20-min Break", "cost": 80, "tier": "medium", "icon": "PauseCircle", "description": "Longer recharge."},
    {"id": "dessert", "name": "Dessert", "cost": 100, "tier": "medium", "icon": "IceCream", "description": "Sweet victory."},
    {"id": "gaming", "name": "Gaming Session", "cost": 200, "tier": "large", "icon": "GameController", "description": "1 hour of gaming."},
    {"id": "movie", "name": "Movie Night", "cost": 250, "tier": "large", "icon": "FilmSlate", "description": "Watch a full movie."},
    {"id": "restaurant", "name": "Restaurant Visit", "cost": 400, "tier": "large", "icon": "ForkKnife", "description": "Dine out."},
    {"id": "shopping", "name": "Small Purchase", "cost": 350, "tier": "large", "icon": "ShoppingBag", "description": "Buy something small."},
    {"id": "outing", "name": "Weekend Outing", "cost": 600, "tier": "large", "icon": "MapTrifold", "description": "Full-day adventure."},
]


# ------------------------- Auth -------------------------
@api_router.post("/auth/register", response_model=AuthOut)
async def register(payload: RegisterIn):
    existing = await db.users.find_one({"email": payload.email.lower()})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    uid = str(uuid.uuid4())
    pw_hash = bcrypt.hashpw(payload.password.encode(), bcrypt.gensalt()).decode()
    doc = {
        "id": uid,
        "name": payload.name,
        "email": payload.email.lower(),
        "password_hash": pw_hash,
        "xp_balance": 0,
        "xp_earned_total": 0,
        "created_at": iso(now_utc()),
    }
    await db.users.insert_one(doc)
    token = make_token(uid)
    user = {k: v for k, v in doc.items() if k != "password_hash"}
    return {"token": token, "user": user}


@api_router.post("/auth/login", response_model=AuthOut)
async def login(payload: LoginIn):
    user = await db.users.find_one({"email": payload.email.lower()})
    if not user or not bcrypt.checkpw(payload.password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = make_token(user["id"])
    user_out = {k: v for k, v in user.items() if k not in ("password_hash", "_id")}
    return {"token": token, "user": user_out}


@api_router.get("/auth/me", response_model=UserOut)
async def me(user=Depends(get_current_user)):
    return user


# ------------------------- Tasks -------------------------
@api_router.get("/tasks")
async def list_tasks(user=Depends(get_current_user), status_filter: Optional[str] = None):
    q = {"user_id": user["id"]}
    if status_filter:
        q["status"] = status_filter
    tasks = await db.tasks.find(q, {"_id": 0}).sort("created_at", -1).to_list(500)
    return tasks


@api_router.post("/tasks")
async def create_task(payload: TaskIn, user=Depends(get_current_user)):
    tid = str(uuid.uuid4())
    doc = payload.model_dump()
    doc.update({
        "id": tid,
        "user_id": user["id"],
        "status": "todo",
        "created_at": iso(now_utc()),
        "completed_at": None,
        "xp_awarded": 0,
        "actual_minutes": None,
    })
    await db.tasks.insert_one(doc)
    doc.pop("_id", None)
    return doc


@api_router.patch("/tasks/{task_id}")
async def update_task(task_id: str, payload: TaskUpdate, user=Depends(get_current_user)):
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(400, "No updates")
    res = await db.tasks.update_one({"id": task_id, "user_id": user["id"]}, {"$set": updates})
    if res.matched_count == 0:
        raise HTTPException(404, "Task not found")
    task = await db.tasks.find_one({"id": task_id}, {"_id": 0})
    return task


@api_router.delete("/tasks/{task_id}")
async def delete_task(task_id: str, user=Depends(get_current_user)):
    await db.tasks.delete_one({"id": task_id, "user_id": user["id"]})
    return {"ok": True}


@api_router.post("/tasks/{task_id}/complete")
async def complete_task(task_id: str, user=Depends(get_current_user)):
    task = await db.tasks.find_one({"id": task_id, "user_id": user["id"]}, {"_id": 0})
    if not task:
        raise HTTPException(404, "Task not found")
    if task.get("status") == "done":
        return task
    on_time = True
    if task.get("due_date"):
        try:
            due = datetime.fromisoformat(task["due_date"].replace("Z", "+00:00"))
            on_time = now_utc() <= due
        except Exception:
            on_time = True
    xp = compute_task_xp(task["difficulty"], task["priority"], task.get("estimated_minutes") or 30, on_time)
    await db.tasks.update_one(
        {"id": task_id},
        {"$set": {"status": "done", "completed_at": iso(now_utc()), "xp_awarded": xp}},
    )
    await db.users.update_one(
        {"id": user["id"]},
        {"$inc": {"xp_balance": xp, "xp_earned_total": xp}},
    )
    await db.xp_events.insert_one({
        "id": str(uuid.uuid4()),
        "user_id": user["id"],
        "type": "task_complete",
        "task_id": task_id,
        "xp": xp,
        "at": iso(now_utc()),
    })
    task["status"] = "done"
    task["xp_awarded"] = xp
    return {"task": task, "xp_awarded": xp}


# ------------------------- Habits -------------------------
@api_router.get("/habits")
async def list_habits(user=Depends(get_current_user)):
    habits = await db.habits.find({"user_id": user["id"]}, {"_id": 0}).to_list(200)
    # attach recent check-ins (last 30 days)
    today = date.today()
    for h in habits:
        checks = await db.habit_checks.find(
            {"habit_id": h["id"], "user_id": user["id"]},
            {"_id": 0}
        ).sort("date", -1).to_list(60)
        h["checks"] = checks
        # streak calc
        streak = 0
        d = today
        check_dates = {c["date"] for c in checks}
        while d.isoformat() in check_dates:
            streak += 1
            d = d - timedelta(days=1)
        h["streak"] = streak
    return habits


@api_router.post("/habits")
async def create_habit(payload: HabitIn, user=Depends(get_current_user)):
    hid = str(uuid.uuid4())
    doc = payload.model_dump()
    doc.update({"id": hid, "user_id": user["id"], "created_at": iso(now_utc())})
    await db.habits.insert_one(doc)
    doc.pop("_id", None)
    doc["checks"] = []
    doc["streak"] = 0
    return doc


@api_router.delete("/habits/{habit_id}")
async def delete_habit(habit_id: str, user=Depends(get_current_user)):
    await db.habits.delete_one({"id": habit_id, "user_id": user["id"]})
    await db.habit_checks.delete_many({"habit_id": habit_id, "user_id": user["id"]})
    return {"ok": True}


@api_router.post("/habits/{habit_id}/check")
async def check_habit(habit_id: str, user=Depends(get_current_user)):
    habit = await db.habits.find_one({"id": habit_id, "user_id": user["id"]})
    if not habit:
        raise HTTPException(404, "Habit not found")
    today = date.today().isoformat()
    existing = await db.habit_checks.find_one({"habit_id": habit_id, "user_id": user["id"], "date": today})
    if existing:
        await db.habit_checks.delete_one({"_id": existing["_id"]})
        return {"checked": False}
    await db.habit_checks.insert_one({
        "id": str(uuid.uuid4()),
        "habit_id": habit_id,
        "user_id": user["id"],
        "date": today,
        "at": iso(now_utc()),
    })
    # small XP bonus for habit check
    xp = 5
    await db.users.update_one({"id": user["id"]}, {"$inc": {"xp_balance": xp, "xp_earned_total": xp}})
    await db.xp_events.insert_one({
        "id": str(uuid.uuid4()), "user_id": user["id"], "type": "habit_check",
        "habit_id": habit_id, "xp": xp, "at": iso(now_utc()),
    })
    return {"checked": True, "xp_awarded": xp}


# ------------------------- Rewards -------------------------
@api_router.get("/rewards/catalog")
async def rewards_catalog(user=Depends(get_current_user)):
    return REWARD_CATALOG


@api_router.post("/rewards/redeem")
async def redeem_reward(payload: RewardRedeemIn, user=Depends(get_current_user)):
    reward = next((r for r in REWARD_CATALOG if r["id"] == payload.reward_id), None)
    if not reward:
        raise HTTPException(404, "Reward not found")
    fresh = await db.users.find_one({"id": user["id"]})
    if fresh["xp_balance"] < reward["cost"]:
        raise HTTPException(400, f"Need {reward['cost'] - fresh['xp_balance']} more XP to unlock this.")
    await db.users.update_one({"id": user["id"]}, {"$inc": {"xp_balance": -reward["cost"]}})
    rec = {
        "id": str(uuid.uuid4()),
        "user_id": user["id"],
        "reward_id": reward["id"],
        "reward_name": reward["name"],
        "cost": reward["cost"],
        "tier": reward["tier"],
        "at": iso(now_utc()),
    }
    await db.reward_redemptions.insert_one(rec)
    rec.pop("_id", None)
    return rec


@api_router.get("/rewards/history")
async def rewards_history(user=Depends(get_current_user)):
    items = await db.reward_redemptions.find({"user_id": user["id"]}, {"_id": 0}).sort("at", -1).to_list(200)
    return items


# ------------------------- Focus Sessions -------------------------
@api_router.post("/sessions")
async def log_session(payload: SessionIn, user=Depends(get_current_user)):
    sid = str(uuid.uuid4())
    xp = max(10, (payload.minutes // 25) * 30)  # 30 XP per Pomodoro
    doc = {
        "id": sid,
        "user_id": user["id"],
        "minutes": payload.minutes,
        "focus_score": payload.focus_score,
        "task_id": payload.task_id,
        "xp_awarded": xp,
        "at": iso(now_utc()),
    }
    await db.focus_sessions.insert_one(doc)
    await db.users.update_one({"id": user["id"]}, {"$inc": {"xp_balance": xp, "xp_earned_total": xp}})
    await db.xp_events.insert_one({
        "id": str(uuid.uuid4()), "user_id": user["id"], "type": "focus_session",
        "session_id": sid, "xp": xp, "at": iso(now_utc()),
    })
    doc.pop("_id", None)
    return doc


@api_router.get("/sessions")
async def list_sessions(user=Depends(get_current_user)):
    items = await db.focus_sessions.find({"user_id": user["id"]}, {"_id": 0}).sort("at", -1).to_list(200)
    return items


# ------------------------- Stats / Dashboard -------------------------
@api_router.get("/stats/dashboard")
async def stats_dashboard(user=Depends(get_current_user)):
    uid = user["id"]
    today = date.today()
    today_iso = today.isoformat()

    # tasks
    all_tasks = await db.tasks.find({"user_id": uid}, {"_id": 0}).to_list(2000)
    done = [t for t in all_tasks if t.get("status") == "done"]
    today_done = [t for t in done if (t.get("completed_at") or "").startswith(today_iso)]
    today_total = [t for t in all_tasks if
                   (t.get("due_date") or "").startswith(today_iso)
                   or (t.get("completed_at") or "").startswith(today_iso)
                   or (t.get("created_at") or "").startswith(today_iso)]
    completion_rate = round((len(done) / len(all_tasks)) * 100) if all_tasks else 0

    # focus sessions
    sessions = await db.focus_sessions.find({"user_id": uid}, {"_id": 0}).to_list(1000)
    today_focus_min = sum(s["minutes"] for s in sessions if s["at"].startswith(today_iso))
    week_focus_min = 0
    week_start = today - timedelta(days=6)
    for s in sessions:
        try:
            d = datetime.fromisoformat(s["at"].replace("Z", "+00:00")).date()
            if week_start <= d <= today:
                week_focus_min += s["minutes"]
        except Exception:
            pass

    # productivity score today (weighted)
    focus_score_avg = 0
    todays_sessions = [s for s in sessions if s["at"].startswith(today_iso)]
    if todays_sessions:
        focus_score_avg = round(sum(s["focus_score"] for s in todays_sessions) / len(todays_sessions))
    prod_score = min(100, len(today_done) * 15 + (today_focus_min // 15) * 5 + focus_score_avg // 4)

    # streak - days with >= 1 completed task
    days_active = set()
    for t in done:
        c = t.get("completed_at") or ""
        if c:
            days_active.add(c[:10])
    for s in sessions:
        days_active.add(s["at"][:10])
    streak = 0
    d = today
    while d.isoformat() in days_active:
        streak += 1
        d = d - timedelta(days=1)

    # 7-day series
    series = []
    for i in range(6, -1, -1):
        day = today - timedelta(days=i)
        di = day.isoformat()
        day_done = sum(1 for t in done if (t.get("completed_at") or "").startswith(di))
        day_min = sum(s["minutes"] for s in sessions if s["at"].startswith(di))
        series.append({"date": di, "label": day.strftime("%a"), "tasks": day_done, "minutes": day_min})

    # habits summary
    habits = await db.habits.find({"user_id": uid}, {"_id": 0}).to_list(200)
    habit_checks_today = await db.habit_checks.count_documents({"user_id": uid, "date": today_iso})

    fresh_user = await db.users.find_one({"id": uid}, {"_id": 0, "password_hash": 0})

    return {
        "productivity_score": prod_score,
        "completion_rate": completion_rate,
        "today_done": len(today_done),
        "today_total": len(today_total),
        "focus_minutes_today": today_focus_min,
        "focus_minutes_week": week_focus_min,
        "streak": streak,
        "series_7d": series,
        "habits_total": len(habits),
        "habits_checked_today": habit_checks_today,
        "xp_balance": fresh_user["xp_balance"],
        "xp_earned_total": fresh_user["xp_earned_total"],
    }


# ------------------------- AI Assistant -------------------------
def _build_system_prompt(user_ctx: dict) -> str:
    return (
        "You are Momentum, an elite productivity coach and AI assistant. "
        "You are warm, direct, insightful, and never repeat generic motivational quotes. "
        "You celebrate specific wins, notice patterns, and give short actionable nudges. "
        f"User context: name={user_ctx.get('name')}, xp_balance={user_ctx.get('xp_balance', 0)}, "
        f"xp_earned_total={user_ctx.get('xp_earned_total', 0)}, streak_days={user_ctx.get('streak', 0)}, "
        f"today_done={user_ctx.get('today_done', 0)}, focus_min_today={user_ctx.get('focus_minutes_today', 0)}. "
        "Keep replies under 160 words unless a plan/review is requested. Use markdown sparingly."
    )


async def _get_user_context(uid: str) -> dict:
    user = await db.users.find_one({"id": uid}, {"_id": 0, "password_hash": 0})
    stats = None
    try:
        # inline lightweight stats
        today_iso = date.today().isoformat()
        done = await db.tasks.count_documents({"user_id": uid, "status": "done", "completed_at": {"$regex": f"^{today_iso}"}})
        sessions = await db.focus_sessions.find({"user_id": uid, "at": {"$regex": f"^{today_iso}"}}, {"_id": 0}).to_list(100)
        focus_min = sum(s["minutes"] for s in sessions)
        stats = {"today_done": done, "focus_minutes_today": focus_min}
    except Exception:
        stats = {}
    return {**user, **stats}


@api_router.post("/ai/chat")
async def ai_chat(payload: ChatIn, user=Depends(get_current_user)):
    ctx = await _get_user_context(user["id"])
    session_id = payload.session_id or f"user-{user['id']}"
    chat = LlmChat(
        api_key=EMERGENT_LLM_KEY,
        session_id=session_id,
        system_message=_build_system_prompt(ctx),
    ).with_model("anthropic", "claude-sonnet-4-5-20250929")
    try:
        reply = await chat.send_message(UserMessage(text=payload.message))
    except Exception as e:
        logging.exception("AI chat failed")
        raise HTTPException(500, f"AI unavailable: {e}")
    # store message history
    await db.ai_messages.insert_many([
        {"id": str(uuid.uuid4()), "user_id": user["id"], "session_id": session_id, "role": "user", "content": payload.message, "at": iso(now_utc())},
        {"id": str(uuid.uuid4()), "user_id": user["id"], "session_id": session_id, "role": "assistant", "content": reply, "at": iso(now_utc())},
    ])
    return {"reply": reply, "session_id": session_id}


@api_router.get("/ai/messages")
async def ai_messages(user=Depends(get_current_user)):
    msgs = await db.ai_messages.find({"user_id": user["id"]}, {"_id": 0}).sort("at", 1).to_list(200)
    return msgs


@api_router.post("/ai/plan-day")
async def ai_plan_day(user=Depends(get_current_user)):
    ctx = await _get_user_context(user["id"])
    tasks = await db.tasks.find({"user_id": user["id"], "status": {"$ne": "done"}}, {"_id": 0}).to_list(50)
    task_list = "\n".join([f"- [{t['priority'].upper()}] {t['title']} ({t['difficulty']}, ~{t.get('estimated_minutes',30)}min)" for t in tasks[:20]]) or "(no tasks yet)"
    prompt = (
        f"Design my day. Here are my open tasks:\n{task_list}\n\n"
        "Return a concise plan with time blocks (morning deep work, mid-day, afternoon), suggested breaks, "
        "which 1-3 tasks to prioritize, and an XP milestone to aim for. Keep it under 220 words with markdown headers."
    )
    chat = LlmChat(
        api_key=EMERGENT_LLM_KEY,
        session_id=f"plan-{user['id']}-{date.today().isoformat()}",
        system_message=_build_system_prompt(ctx),
    ).with_model("anthropic", "claude-sonnet-4-5-20250929")
    try:
        reply = await chat.send_message(UserMessage(text=prompt))
    except Exception as e:
        raise HTTPException(500, f"AI unavailable: {e}")
    return {"plan": reply}


@api_router.post("/ai/evening-review")
async def ai_evening_review(user=Depends(get_current_user)):
    ctx = await _get_user_context(user["id"])
    today_iso = date.today().isoformat()
    done = await db.tasks.find({"user_id": user["id"], "status": "done", "completed_at": {"$regex": f"^{today_iso}"}}, {"_id": 0}).to_list(100)
    open_tasks = await db.tasks.count_documents({"user_id": user["id"], "status": {"$ne": "done"}})
    sessions_today = await db.focus_sessions.find({"user_id": user["id"], "at": {"$regex": f"^{today_iso}"}}, {"_id": 0}).to_list(100)
    focus_min = sum(s["minutes"] for s in sessions_today)
    done_titles = ", ".join([t["title"] for t in done]) or "(none)"
    prompt = (
        f"Give me my evening review. Today I completed: {done_titles}. "
        f"I did {focus_min} minutes of focused work. {open_tasks} open tasks remain. "
        "Recognize a specific win, spot one pattern, and suggest exactly one thing to change tomorrow. "
        "Under 180 words."
    )
    chat = LlmChat(
        api_key=EMERGENT_LLM_KEY,
        session_id=f"review-{user['id']}-{today_iso}",
        system_message=_build_system_prompt(ctx),
    ).with_model("anthropic", "claude-sonnet-4-5-20250929")
    try:
        reply = await chat.send_message(UserMessage(text=prompt))
    except Exception as e:
        raise HTTPException(500, f"AI unavailable: {e}")
    return {"review": reply, "completed": len(done), "focus_minutes": focus_min, "open_tasks": open_tasks}


@api_router.get("/")
async def root():
    return {"service": "momentum", "status": "ok"}


app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
