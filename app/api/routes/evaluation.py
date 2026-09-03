"""
RAGAs evaluation API endpoints.
Provides endpoints to evaluate RAG pipeline quality.
"""
import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.evaluation.ragas_evaluator import ragas_evaluator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/evaluate", tags=["Evaluation"])


class SingleEvalRequest(BaseModel):
    question: str = Field(..., description="The user's question.")
    answer: str = Field(..., description="The generated answer.")
    contexts: List[str] = Field(..., description="List of retrieved context strings.")
    ground_truth: Optional[str] = Field(None, description="Optional expected answer.")


class BatchEvalRequest(BaseModel):
    questions: List[str] = Field(..., description="List of user questions.")
    answers: List[str] = Field(..., description="List of generated answers.")
    contexts: List[List[str]] = Field(..., description="List of context lists.")
    ground_truths: Optional[List[str]] = Field(None, description="Optional list of expected answers.")


@router.post("")
async def evaluate_single(request: SingleEvalRequest) -> Dict[str, Any]:
    """Run RAGAs evaluation on a single query/response pair."""
    if not request.question.strip() or not request.answer.strip():
        raise HTTPException(status_code=400, detail="Question and answer cannot be empty.")

    result = ragas_evaluator.evaluate_single(
        question=request.question,
        answer=request.answer,
        contexts=request.contexts,
        ground_truth=request.ground_truth,
    )
    return result


@router.post("/batch")
async def evaluate_batch(request: BatchEvalRequest) -> Dict[str, Any]:
    """Run RAGAs evaluation on a batch of query/response pairs."""
    if len(request.questions) != len(request.answers):
        raise HTTPException(
            status_code=400,
            detail="Questions and answers lists must have the same length.",
        )
    if len(request.questions) != len(request.contexts):
        raise HTTPException(
            status_code=400,
            detail="Questions and contexts lists must have the same length.",
        )

    result = ragas_evaluator.evaluate_batch(
        questions=request.questions,
        answers=request.answers,
        contexts_list=request.contexts,
        ground_truths=request.ground_truths,
    )
    return result
