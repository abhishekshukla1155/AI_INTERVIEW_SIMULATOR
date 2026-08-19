from datetime import datetime, timezone
from src.database.supabase_client import supabase

def save_interview(topic: str, difficulty: str, question_count: int, score: float):
    """
    Inserts a completed interview record into the Supabase 'interviews' table.
    """
    record = {
        "topic": topic,
        "difficulty": difficulty,
        "question_count": question_count,
        "score": score,
        "completed_at": datetime.now(timezone.utc).isoformat()
    }
    response = supabase.table("interviews").insert(record).execute()
    return response.data

def get_interviews():
    """
    Fetches all completed interview records from Supabase, sorted by completed_at descending (newest first).
    """
    response = (
        supabase.table("interviews")
        .select("*")
        .order("completed_at", desc=True)
        .execute()
    )
    return response.data

