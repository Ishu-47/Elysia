import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Float, ForeignKey, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.audio import ALLOWED_EXTENSIONS
from src.auth import create_access_token, get_current_user_id, hash_password, verify_password
from src.pipeline import run_pipeline

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/elysia.db")
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class CallRecord(Base):
    __tablename__ = "calls"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=False)
    file_name = Column(String, nullable=False)
    status = Column(String, default="processing", nullable=False)
    risk_score = Column(Float, nullable=True)
    risk_level = Column(String, nullable=True)
    result_json = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


Base.metadata.create_all(bind=engine)

app = FastAPI(title="Elysia — Beyond What Is Said")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AuthRequest(BaseModel):
    email: str
    password: str


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _process_call_bg(call_id: str, saved_path: str):
    db = SessionLocal()
    try:
        record = db.query(CallRecord).filter(CallRecord.id == call_id).first()
        if not record:
            return
        result = run_pipeline(saved_path)
        record.status = "completed"
        record.risk_score = result["risk_summary"]["score"]
        record.risk_level = result["risk_summary"]["level"]
        record.result_json = json.dumps(result)
        db.commit()
    except Exception as e:
        record = db.query(CallRecord).filter(CallRecord.id == call_id).first()
        if record:
            record.status = "failed"
            record.error = str(e)
            db.commit()
    finally:
        db.close()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/auth/register")
def register(body: AuthRequest, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if len(body.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email already registered.")

    user = User(id=str(uuid.uuid4()), email=email, password_hash=hash_password(body.password))
    db.add(user)
    db.commit()
    return {"access_token": create_access_token(user.id, user.email), "email": user.email}


@app.post("/auth/login")
def login(body: AuthRequest, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return {"access_token": create_access_token(user.id, user.email), "email": user.email}


@app.post("/calls/upload")
def upload_call(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{ext}'.")

    call_id = str(uuid.uuid4())
    saved_path = UPLOAD_DIR / f"{call_id}{ext}"
    with saved_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    record = CallRecord(id=call_id, user_id=user_id, file_name=file.filename, status="processing")
    db.add(record)
    db.commit()

    background_tasks.add_task(_process_call_bg, call_id, str(saved_path))
    return {"call_id": call_id, "status": "processing"}


@app.get("/calls")
def list_calls(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(CallRecord)
        .filter(CallRecord.user_id == user_id)
        .order_by(CallRecord.created_at.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "file_name": r.file_name,
            "status": r.status,
            "risk_score": r.risk_score,
            "risk_level": r.risk_level,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/calls/{call_id}")
def get_call(
    call_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    r = db.query(CallRecord).filter(CallRecord.id == call_id, CallRecord.user_id == user_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Call not found")
    return {
        "id": r.id,
        "file_name": r.file_name,
        "status": r.status,
        "risk_score": r.risk_score,
        "risk_level": r.risk_level,
        "error": r.error,
        "result": json.loads(r.result_json) if r.result_json else None,
    }