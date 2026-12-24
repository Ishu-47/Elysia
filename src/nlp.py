import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

INTENT_MODEL_DIR = "models/intent_distilbert_v2"
EMOTION_MODEL_DIR = "models/emotion_go_distilbert"

HIGH_RISK_INTENTS = {
    "delete_account",
    "complaint",
    "payment_issue",
    "contact_human_agent",
    "get_refund",
}
MEDIUM_RISK_INTENTS = {
    "cancel_order",
    "track_refund",
    "registration_problems",
}
NEG_EMOTIONS = {"anger", "sadness", "fear"}

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_models = {}


def _load_model(model_dir: str):
    if model_dir not in _models:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(_device)
        model.eval()
        _models[model_dir] = (tok, model)
    return _models[model_dir]


def _predict_probs(model_dir: str, texts: list[str], max_length: int) -> tuple[torch.Tensor, dict]:
    tok, model = _load_model(model_dir)
    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(_device)
    with torch.no_grad():
        logits = model(**enc).logits
    assert logits.shape == (len(texts), model.config.num_labels), f"Bad logits shape: {logits.shape}"
    probs = torch.softmax(logits, dim=-1).cpu()
    return probs, model.config.id2label


def score_turn(intent: str, intent_conf: float, emotion: str, neg_prob: float) -> dict:
    reasons = []
    emo_pts = round(neg_prob * 40.0, 1)
    if neg_prob >= 0.4:
        reasons.append(f"negative emotion ({emotion}, neg_prob={neg_prob:.2f}) +{emo_pts}")

    if intent in HIGH_RISK_INTENTS:
        intent_pts = 35.0
        reasons.append(f"high-risk intent ({intent}, conf={intent_conf:.2f}) +{intent_pts}")
    elif intent in MEDIUM_RISK_INTENTS:
        intent_pts = 15.0
        reasons.append(f"medium-risk intent ({intent}, conf={intent_conf:.2f}) +{intent_pts}")
    else:
        intent_pts = 0.0

    turn_risk = round(min(100.0, emo_pts + intent_pts), 1)
    return {"turn_risk": turn_risk, "reasons": reasons}


def analyze_transcript(transcript: dict) -> dict:
    segments = transcript["segments"]
    cust_indices = [i for i, s in enumerate(segments) if s.get("speaker") == "customer"]

    if not cust_indices:
        return {**transcript, "risk_summary": {"score": 0.0, "level": "low", "factors": []}}

    cust_texts = [segments[i]["text"] for i in cust_indices]
    intent_probs, intent_id2label = _predict_probs(INTENT_MODEL_DIR, cust_texts, max_length=64)
    emotion_probs, emotion_id2label = _predict_probs(EMOTION_MODEL_DIR, cust_texts, max_length=64)

    neg_ids = [idx for idx, lbl in emotion_id2label.items() if lbl in NEG_EMOTIONS]
    turn_risks = []

    for row, seg_idx in enumerate(cust_indices):
        i_id = int(intent_probs[row].argmax().item())
        i_conf = round(float(intent_probs[row, i_id].item()), 3)
        i_label = intent_id2label[i_id]

        e_id = int(emotion_probs[row].argmax().item())
        e_conf = round(float(emotion_probs[row, e_id].item()), 3)
        e_label = emotion_id2label[e_id]
        neg_prob = round(float(emotion_probs[row, neg_ids].sum().item()), 3)

        risk_info = score_turn(i_label, i_conf, e_label, neg_prob)
        turn_risks.append((segments[seg_idx]["segment_id"], risk_info["turn_risk"]))

        segments[seg_idx]["nlp"] = {
            "intent": i_label,
            "intent_conf": i_conf,
            "emotion": e_label,
            "emotion_conf": e_conf,
            "neg_emotion_prob": neg_prob,
            **risk_info,
        }

    # Call-level aggregation
    scores = [r for _, r in turn_risks]
    base_risk = max(scores)
    risky_turns = sum(1 for r in scores if r >= 40.0)
    repeat_bonus = 15.0 * max(0, risky_turns - 1)
    escalation_bonus = 10.0 if len(scores) >= 2 and scores[-1] > scores[0] else 0.0

    final_score = round(min(100.0, base_risk + repeat_bonus + escalation_bonus), 1)
    level = "high" if final_score >= 65 else ("medium" if final_score >= 35 else "low")

    factors = [f"peak turn risk = {base_risk}"]
    if repeat_bonus:
        factors.append(f"multiple risky turns ({risky_turns}) +{repeat_bonus}")
    if escalation_bonus:
        factors.append(f"sentiment/risk escalated across call +{escalation_bonus}")

    return {
        **transcript,
        "risk_summary": {
            "score": final_score,
            "level": level,
            "factors": factors,
            "top_risk_turns": [
                {"segment_id": sid, "turn_risk": r}
                for sid, r in sorted(turn_risks, key=lambda x: x[1], reverse=True)
            ],
        },
    }


if __name__ == "__main__":
    in_path = Path("data/transcripts/sample_call_multi.json")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    analyzed = analyze_transcript(data)

    out_path = Path("data/transcripts/sample_call_multi_analyzed.json")
    out_path.write_text(json.dumps(analyzed, indent=2), encoding="utf-8")

    print("Saved:", out_path)
    print("Call Risk:", analyzed["risk_summary"])
    print("\n--- CUSTOMER TURNS ---")
    for s in analyzed["segments"]:
        if s["speaker"] == "customer":
            n = s["nlp"]
            print(f"[seg {s['segment_id']} | {s['start']}s->{s['end']}s] {s['text']}")
            print(f"   intent={n['intent']} ({n['intent_conf']}) | emotion={n['emotion']} ({n['emotion_conf']}, neg={n['neg_emotion_prob']}) | turn_risk={n['turn_risk']}")
            print(f"   reasons={n['reasons']}")