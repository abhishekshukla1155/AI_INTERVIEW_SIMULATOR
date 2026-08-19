import csv
import os
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.phase3_predict import predict_semantic_score
from src.phase3_model import SemanticEvaluatorModel
from src.database.supabase_client import supabase
from src.database.interview_repository import save_interview, get_interviews
from contextlib import asynccontextmanager
import uvicorn

# --- Global Model Storage ---
evaluator = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load model globally once on startup.
    """
    global evaluator
    print("Loading AI Interview Model...")
    evaluator = SemanticEvaluatorModel()
    try:
        evaluator.load_model("saved_model_phase3")
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
    yield
    # Clean up on shutdown if needed
    print("Shutting down API...")

# --- FastAPI App ---
app = FastAPI(
    title="AI Interview Evaluation API",
    description="API for semantic and logical correctness evaluation of interview answers.",
    lifespan=lifespan
)

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5174",
    "http://localhost:5173",
    "http://127.0.0.1:5174",
    "http://127.0.0.1:5173",
    "https://intervaiq-frontend-vvt7.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Schemas ---
class EvaluationRequest(BaseModel):
    question: str
    reference: str
    user: str

class EvaluationResponse(BaseModel):
    score: float
    feedback: str

class QuestionItem(BaseModel):
    id: int
    question: str
    reference: str

class InterviewSaveRequest(BaseModel):
    topic: str
    difficulty: str
    question_count: int
    score: float

# --- Endpoints ---

@app.get("/questions", response_model=List[QuestionItem])
async def get_questions():
    """
    Reads interview questions from interview_questions.csv and returns question/reference pairs.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "interview_questions.csv")
    if not os.path.exists(csv_path):
        csv_path = "interview_questions.csv"
        
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=500, detail="interview_questions.csv not found")

    questions_list = []
    try:
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                try:
                    qid = int(row.get("qid", idx))
                except (ValueError, TypeError):
                    qid = idx
                
                q_text = row.get("question", "").strip()
                ref_text = row.get("answer", "").strip()
                
                if q_text and ref_text:
                    questions_list.append(QuestionItem(
                        id=qid,
                        question=q_text,
                        reference=ref_text
                    ))
        return questions_list
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading questions: {str(e)}")

# --- Endpoints ---

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "healthy", "service": "AI Interview Evaluator"}

@app.get("/db-test")
def database_test():
    response = (
        supabase
        .table("interviews")
        .select("*")
        .limit(1)
        .execute()
    )

    return {
        "database": "connected",
        "data": response.data
    }

@app.post("/interviews")
async def save_interview_endpoint(request: InterviewSaveRequest):
    """
    Saves a completed interview summary to the Supabase database.
    """
    # Validation rules
    if not request.topic or not request.topic.strip():
        raise HTTPException(status_code=400, detail="Topic must not be empty.")
    if not request.difficulty or not request.difficulty.strip():
        raise HTTPException(status_code=400, detail="Difficulty must not be empty.")
    if request.question_count <= 0:
        raise HTTPException(status_code=400, detail="Question count must be greater than 0.")
    if request.score < 0.0 or request.score > 10.0:
        raise HTTPException(status_code=400, detail="Score must be between 0.0 and 10.0.")

    try:
        data = save_interview(
            topic=request.topic.strip(),
            difficulty=request.difficulty.strip(),
            question_count=request.question_count,
            score=request.score
        )
        return {
            "success": True,
            "message": "Interview saved successfully",
            "data": data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save interview: {str(e)}")

@app.get("/interviews")
async def get_interviews_endpoint():
    """
    Fetches all completed interview records from Supabase sorted newest first.
    """
    try:
        data = get_interviews()
        return {
            "success": True,
            "data": data if data is not None else []
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch interviews: {str(e)}")

@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(request: EvaluationRequest):
    """
    Evaluates the user's answer against the reference answer.
    """
    if evaluator is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # 1. Get prediction from ML logic
        result = predict_semantic_score(
            request.question,
            request.reference,
            request.user,
            evaluator=evaluator
        )
        
        if result is None:
            raise HTTPException(status_code=500, detail="Prediction failed")

        score = result["score"]

        # 2. Feedback Logic
        if score >= 8.0:
            feedback = "Excellent answer"
        elif score >= 5.0:
            feedback = "Partially correct"
        else:
            feedback = "Incorrect answer"

        return EvaluationResponse(
            score=score,
            feedback=feedback
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
