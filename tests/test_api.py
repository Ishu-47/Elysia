import pytest
from fastapi.testclient import TestClient
from src.audio import validate_audio
import src.api as api_module

client = TestClient(api_module.app)


# --- 1. Audio Validation Edge Cases ---

def test_validate_audio_missing_file():
    with pytest.raises(FileNotFoundError):
        validate_audio("data/does_not_exist.wav")


def test_validate_audio_bad_extension(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio")
    with pytest.raises(ValueError, match="Unsupported format"):
        validate_audio(str(bad))


def test_validate_audio_empty_file(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate_audio(str(empty))


def test_validate_audio_corrupt_wav(tmp_path):
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"NOT_A_REAL_WAV_HEADER_1234567890")
    with pytest.raises(ValueError):
        validate_audio(str(corrupt))


# --- 2. Auth, Upload & User Isolation ---

def test_auth_and_user_isolation(monkeypatch):
    # Stub out heavy ML/Gemini pipeline for fast, deterministic API testing
    fake_result = {
        "metadata": {"file_name": "test.wav", "format": ".wav", "size_mb": 0.1, "duration_sec": 5.0},
        "inference_time_sec": 0.5,
        "diarization_method": "heuristic_v1",
        "segments": [],
        "risk_summary": {"score": 42.0, "level": "medium", "factors": ["mock"], "top_risk_turns": []},
        "retrieved_policies": [],
        "report": {"summary": "Mock summary", "churn_warning": False, "recommended_actions": [], "evidence": [], "policy_compliance_notes": ""},
    }
    monkeypatch.setattr(api_module, "run_pipeline", lambda path: fake_result)

    # Unauthenticated request rejected
    assert client.get("/calls").status_code == 401

    # Register User A (unique email per test run)
    import uuid
    email_a = f"a_{uuid.uuid4().hex[:8]}@elysia.ai"
    email_b = f"b_{uuid.uuid4().hex[:8]}@elysia.ai"

    r_a = client.post("/auth/register", json={"email": email_a, "password": "password123"})
    assert r_a.status_code == 200
    token_a = r_a.json()["access_token"]

    # Duplicate email -> 409
    assert client.post("/auth/register", json={"email": email_a, "password": "password123"}).status_code == 409

    # Wrong password -> 401
    assert client.post("/auth/login", json={"email": email_a, "password": "wrong"}).status_code == 401

    # Unsupported upload extension -> 400
    bad_up = client.post(
        "/calls/upload",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("malware.exe", b"123", "application/octet-stream")},
    )
    assert bad_up.status_code == 400

    # Valid upload -> 200 & completes via mocked pipeline
    up = client.post(
        "/calls/upload",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("test.wav", b"RIFF....WAVE", "audio/wav")},
    )
    assert up.status_code == 200
    call_id = up.json()["call_id"]

    # User A can read their call
    detail_a = client.get(f"/calls/{call_id}", headers={"Authorization": f"Bearer {token_a}"})
    assert detail_a.status_code == 200
    assert detail_a.json()["status"] == "completed"
    assert detail_a.json()["risk_score"] == 42.0

    # Register User B -> cannot access User A's call (404)
    r_b = client.post("/auth/register", json={"email": email_b, "password": "password123"})
    token_b = r_b.json()["access_token"]
    detail_b = client.get(f"/calls/{call_id}", headers={"Authorization": f"Bearer {token_b}"})
    assert detail_b.status_code == 404