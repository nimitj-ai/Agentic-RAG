"""
RAGAs-based evaluation for the Agentic RAG application.
Evaluates retrieval and generation quality using standard RAG metrics.
"""
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class RAGAsEvaluator:
    """
    Evaluates RAG pipeline quality using RAGAs metrics:
    - Faithfulness: Is the answer grounded in the context?
    - Answer Relevancy: Is the answer relevant to the question?
    - Context Precision: Are the retrieved contexts precise?
    - Context Recall: Do retrieved contexts cover the ground truth?
    """

    def __init__(self):
        self._ragas_available = None

    def _check_ragas(self) -> bool:
        """Lazy-check if ragas is installed."""
        if self._ragas_available is None:
            try:
                import ragas
                self._ragas_available = True
            except ImportError:
                self._ragas_available = False
                logger.warning(
                    "RAGAs not installed. Install with: pip install ragas"
                )
        return self._ragas_available

    def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a single RAG query/response pair.

        Args:
            question: The user's original question.
            answer: The generated answer.
            contexts: List of retrieved context strings.
            ground_truth: Optional expected answer for recall metrics.

        Returns:
            Dict with metric scores.
        """
        if not self._check_ragas():
            return self._fallback_evaluate(question, answer, contexts, ground_truth)

        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from datasets import Dataset

            # Build the evaluation dataset
            eval_data = {
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
            }

            metrics = [faithfulness, answer_relevancy, context_precision]

            if ground_truth:
                eval_data["ground_truth"] = [ground_truth]
                metrics.append(context_recall)

            dataset = Dataset.from_dict(eval_data)

            results = evaluate(
                dataset=dataset,
                metrics=metrics,
            )

            scores = {}
            if hasattr(results, "to_pandas"):
                df = results.to_pandas()
                for col in df.columns:
                    if col not in ["question", "answer", "contexts", "ground_truth"]:
                        scores[col] = float(df[col].iloc[0])
            else:
                scores = dict(results) if results else {}

            logger.info(f"RAGAs evaluation scores: {scores}")
            return {
                "scores": scores,
                "status": "success",
                "evaluator": "ragas",
            }
        except Exception as e:
            logger.error(f"RAGAs evaluation failed: {e}")
            return self._fallback_evaluate(question, answer, contexts, ground_truth)

    def evaluate_batch(
        self,
        questions: List[str],
        answers: List[str],
        contexts_list: List[List[str]],
        ground_truths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a batch of RAG query/response pairs.

        Args:
            questions: List of user questions.
            answers: List of generated answers.
            contexts_list: List of context lists (one per question).
            ground_truths: Optional list of expected answers.

        Returns:
            Dict with aggregated metric scores.
        """
        if not self._check_ragas():
            return {
                "scores": {},
                "status": "error",
                "message": "RAGAs not installed.",
            }

        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from datasets import Dataset

            eval_data = {
                "question": questions,
                "answer": answers,
                "contexts": contexts_list,
            }

            metrics = [faithfulness, answer_relevancy, context_precision]

            if ground_truths:
                eval_data["ground_truth"] = ground_truths
                metrics.append(context_recall)

            dataset = Dataset.from_dict(eval_data)

            results = evaluate(
                dataset=dataset,
                metrics=metrics,
            )

            # Aggregate scores
            scores = {}
            if hasattr(results, "to_pandas"):
                df = results.to_pandas()
                for col in df.columns:
                    if col not in ["question", "answer", "contexts", "ground_truth"]:
                        scores[col] = {
                            "mean": float(df[col].mean()),
                            "min": float(df[col].min()),
                            "max": float(df[col].max()),
                            "values": df[col].tolist(),
                        }

            return {
                "scores": scores,
                "total_samples": len(questions),
                "status": "success",
                "evaluator": "ragas",
            }
        except Exception as e:
            logger.error(f"RAGAs batch evaluation failed: {e}")
            return {
                "scores": {},
                "status": "error",
                "message": str(e),
            }

    @staticmethod
    def _fallback_evaluate(
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Simple heuristic evaluation when RAGAs is unavailable."""
        scores = {}

        # Basic relevance: check if answer words overlap with question
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        if answer_words:
            scores["answer_relevancy_heuristic"] = len(
                question_words & answer_words
            ) / max(len(question_words), 1)

        # Basic faithfulness: check if answer words overlap with contexts
        context_words = set()
        for ctx in contexts:
            context_words.update(ctx.lower().split())
        if answer_words and context_words:
            scores["faithfulness_heuristic"] = len(
                answer_words & context_words
            ) / max(len(answer_words), 1)

        # Basic context recall if ground truth available
        if ground_truth:
            gt_words = set(ground_truth.lower().split())
            if gt_words and context_words:
                scores["context_recall_heuristic"] = len(
                    gt_words & context_words
                ) / max(len(gt_words), 1)

        return {
            "scores": scores,
            "status": "success",
            "evaluator": "heuristic_fallback",
            "message": "RAGAs not installed. Using heuristic scoring.",
        }


# Global singleton
ragas_evaluator = RAGAsEvaluator()
