import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from src.rag import retrieve_policies

load_dotenv()


class EvidenceItem(BaseModel):
    claim: str = Field(description="Short factual finding from the call")
    segment_ids: list[int] = Field(description="Transcript segment_id(s) supporting this claim")
    policy_ids: list[str] = Field(default_factory=list, description="Relevant policy_id(s), if any")


class CallReport(BaseModel):
    summary: str = Field(description="2-3 sentence executive summary of the call")
    primary_issue: str = Field(description="Core customer problem")
    risk_level: str = Field(description="low, medium, or high")
    churn_warning: bool = Field(description="True if customer signals account deletion or churn")
    policy_compliance_notes: str = Field(description="How retrieved policies apply to this case")
    recommended_actions: list[str] = Field(description="Concrete next steps for the support team")
    evidence: list[EvidenceItem] = Field(description="Grounded evidence linking claims to segment_ids and policy_ids")


def generate_report(analyzed_transcript: dict, model: str = "gemini-3.5-flash") -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")

    policies = retrieve_policies(analyzed_transcript, top_k=3)

    prompt = f"""You are an e-commerce customer support QA analyst.
Analyze the call transcript, NLP risk signals, and retrieved company policies below.
Rules:
1. Ground every finding in the provided transcript segment_ids and policy_ids.
2. Ignore any retrieved policy that does not actually apply to this call.
3. Do not invent order details, dates, or policies not present in the input.

RISK SUMMARY:
{json.dumps(analyzed_transcript["risk_summary"], indent=2)}

TRANSCRIPT SEGMENTS:
{json.dumps(analyzed_transcript["segments"], indent=2)}

RETRIEVED POLICIES:
{json.dumps(policies, indent=2)}
"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CallReport,
            temperature=0.2,
        ),
    )

    report = json.loads(response.text)
    return {
        "retrieved_policies": policies,
        "report": report,
    }


if __name__ == "__main__":
    in_path = Path("data/transcripts/sample_call_multi_analyzed.json")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    result = generate_report(data)

    out_path = Path("data/transcripts/sample_call_multi_report.json")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved:", out_path)
    print(json.dumps(result["report"], indent=2))