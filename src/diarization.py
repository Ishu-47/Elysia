import json
from pathlib import Path

AGENT_CUES = (
    "thank you for calling",
    "thanks for calling",
    "how can i help",
    "how may i help",
    "let me check",
    "i can help you with that",
    "could you please provide",
    "can i have your order",
    "sorry for the inconvenience",
)

CUSTOMER_CUES = (
    "my order",
    "i want a refund",
    "i need to cancel",
    "i have been waiting",
    "i was charged",
    "my account",
    "my package",
    "this is ridiculous",
)


def _score_speaker(text: str) -> str | None:
    low = text.lower()
    agent_hits = sum(1 for c in AGENT_CUES if c in low)
    cust_hits = sum(1 for c in CUSTOMER_CUES if c in low)
    if agent_hits > cust_hits:
        return "agent"
    if cust_hits > agent_hits:
        return "customer"
    return None


def assign_speakers(segments: list[dict], pause_threshold_sec: float = 0.6) -> list[dict]:
    """
    Two-speaker heuristic:
    1. Use cue phrases when present.
    2. Otherwise alternate speakers when the gap between segments >= pause_threshold_sec.
    3. Default first segment to 'agent' (standard support call opening).
    """
    labeled = []
    prev_speaker = None
    prev_end = 0.0

    for seg in segments:
        cue_speaker = _score_speaker(seg["text"])
        gap = seg["start"] - prev_end

        if cue_speaker is not None:
            speaker = cue_speaker
        elif prev_speaker is None:
            speaker = "agent"
        elif gap >= pause_threshold_sec:
            speaker = "customer" if prev_speaker == "agent" else "agent"
        else:
            speaker = prev_speaker

        labeled.append({**seg, "speaker": speaker})
        prev_speaker = speaker
        prev_end = seg["end"]

    return labeled


def save_transcript(result: dict, out_dir: str = "data/transcripts") -> Path:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(result["metadata"]["file_name"]).stem
    out_path = Path(out_dir) / f"{stem}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out_path