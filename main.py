from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.phase3_predict import predict_semantic_score
from src.phase3_model import SemanticEvaluatorModel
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

# --- Schemas ---
class EvaluationRequest(BaseModel):
    question: str
    reference: str
    user: str

class EvaluationResponse(BaseModel):
    score: float
    feedback: str

# --- Endpoints ---

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "healthy", "service": "AI Interview Evaluator"}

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
