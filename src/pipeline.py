from src.audio import transcribe_audio
from src.diarization import assign_speakers
from src.nlp import analyze_transcript
from src.report import generate_report


def run_pipeline(file_path: str) -> dict:
    """Run full audio -> diarization -> NLP/risk -> RAG + Gemini report pipeline."""
    transcript = transcribe_audio(file_path)
    transcript["diarization_method"] = "heuristic_v1"
    transcript["segments"] = assign_speakers(transcript["segments"])

    analyzed = analyze_transcript(transcript)
    report_bundle = generate_report(analyzed)

    return {
        **analyzed,
        "retrieved_policies": report_bundle["retrieved_policies"],
        "report": report_bundle["report"],
    }