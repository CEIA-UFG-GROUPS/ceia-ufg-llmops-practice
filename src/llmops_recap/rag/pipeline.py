"""RAG pipeline: topic classification -> retrieval -> feature reranking -> LLM answer.

1. The topic classifier (MLflow champion) predicts the question's topic; the search
   is restricted to that topic only when the probability is >= `TOPIC_MIN_PROBA`.
   A filtered search with no hits falls back to an unfiltered one.
2. Candidates are reranked with the Feast online features (source quality,
   freshness). If the feature store is unavailable the reranking is skipped.
3. The top-k passages fill the variant's prompt (MLflow Prompt Registry, with the
   local `rag.prompts` fallback) and the LLM answers.

Missing pieces degrade instead of failing: no classifier -> no topic filter,
no feature store -> no reranking. LLM failures surface as `LLMError`.
"""

import logging
import time
from pathlib import Path
from typing import Any

import openai
from pydantic import BaseModel
from qdrant_client import QdrantClient

from llmops_recap.classifier.train import predict_topic
from llmops_recap.config import Settings
from llmops_recap.features.store import get_online_stats, rerank
from llmops_recap.index.embeddings import Embedder
from llmops_recap.index.store import Hit, search
from llmops_recap.llm import chat
from llmops_recap.tracking.registry import load_prompt

logger = logging.getLogger(__name__)

TOPIC_MIN_PROBA = 0.6
DEFAULT_K = 5
# Candidates fetched per answer: reranking picks the final top-k among them.
CANDIDATE_FACTOR = 3


class RagAnswer(BaseModel):
    answer: str
    variant: str
    topic: str | None
    topic_proba: float
    hits: list[Hit]
    latency_ms: float
    provider: str
    model: str


def format_context(hits: list[Hit]) -> str:
    """Numbered passages `[n] (source) text`, the numbering the v2 prompt cites."""
    return "\n\n".join(f"[{i}] ({hit.source}) {hit.text}" for i, hit in enumerate(hits, 1))


class RagPipeline:
    """Answers questions for one RAG variant (`settings.rag_variant`).

    Every external dependency is injected: `embedder`, `qdrant`, `classifier`
    (sklearn pipeline or None to disable the topic filter), `llm_client` (None ->
    built per call from settings) and `feature_repo` (None -> no reranking).
    `prompt_template` overrides the Prompt Registry lookup.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder,
        qdrant: QdrantClient,
        classifier: Any | None,
        llm_client: openai.OpenAI | None = None,
        feature_repo: str | Path | None = "feature_repo",
        k: int = DEFAULT_K,
        prompt_template: str | None = None,
    ) -> None:
        self.settings = settings
        self.variant = settings.rag_variant
        self.embedder = embedder
        self.qdrant = qdrant
        self.classifier = classifier
        self.llm_client = llm_client
        self.feature_repo = feature_repo
        self.k = k
        self.prompt_template = prompt_template or load_prompt(self.variant, settings=settings)
        self._rerank_warned = False

    @property
    def provider(self) -> str:
        return self.settings.llm_provider

    @property
    def model(self) -> str:
        return self.settings.resolved_model

    def classify(self, question: str) -> tuple[str | None, float]:
        if self.classifier is None:
            return None, 0.0
        return predict_topic(self.classifier, question)

    def _search(self, question: str, topic: str | None) -> list[Hit]:
        return search(
            question,
            embedder=self.embedder,
            client=self.qdrant,
            collection=self.settings.qdrant_collection,
            k=self.k * CANDIDATE_FACTOR,
            topic=topic,
        )

    def retrieve(self, question: str, topic: str | None, proba: float) -> list[Hit]:
        filter_topic = topic if topic is not None and proba >= TOPIC_MIN_PROBA else None
        hits = self._search(question, filter_topic)
        if filter_topic is not None and not hits:
            logger.info("No hits for topic '%s'; searching without filter", filter_topic)
            hits = self._search(question, None)
        return self._rerank(hits)[: self.k]

    def _rerank(self, hits: list[Hit]) -> list[Hit]:
        if not hits or self.feature_repo is None:
            return hits
        try:
            stats = get_online_stats([h.chunk_id for h in hits], repo_path=self.feature_repo)
        except Exception as exc:  # noqa: BLE001 - any feature store failure -> no reranking
            log = logger.debug if self._rerank_warned else logger.warning
            log("Feature store unavailable (%s); skipping rerank", exc)
            self._rerank_warned = True
            return hits
        return rerank(hits, stats)

    def answer(self, question: str) -> RagAnswer:
        started = time.perf_counter()
        topic, proba = self.classify(question)
        hits = self.retrieve(question, topic, proba)
        prompt = self.prompt_template.format(context=format_context(hits), question=question)
        text = chat([{"role": "user", "content": prompt}], self.settings, client=self.llm_client)
        return RagAnswer(
            answer=text,
            variant=self.variant,
            topic=topic,
            topic_proba=proba,
            hits=hits,
            latency_ms=(time.perf_counter() - started) * 1000,
            provider=self.provider,
            model=self.model,
        )
