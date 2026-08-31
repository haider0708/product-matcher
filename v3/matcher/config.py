import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DataConfig(BaseModel):
    input_root: str = "retail fresh data"
    output_root: str = "output"
    state_db: str = "state/matcher_v3.sqlite"
    cache_dir: str = ".cache"
    logs_dir: str = "logs"


class IngestConfig(BaseModel):
    min_title_chars: int = 3


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-m3"
    fallback_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str = "auto"
    batch_size: int = 48
    knn_top_k: int = 15
    knn_min_similarity: float = 0.55


class RerankerConfig(BaseModel):
    # The model's IDENTITY, and part of the reranker cache key. Must stay portable: it
    # named a local directory for a while, which put one machine's filesystem layout in
    # the committed config and made a fresh clone fail at load time.
    model: str = "BAAI/bge-reranker-v2-m3"
    # Where those weights actually live, when they are not coming from the hub. Separate
    # from `model` so pointing at a hand-fetched copy does not change the cache identity
    # and silently orphan every score already computed. Leave empty to use the hub.
    model_path: str = ""
    batch_size: int = 16
    accept_threshold: float = 0.93
    reject_threshold: float = 0.10

    @property
    def resolved_model_path(self):
        """Local weights directory, env first so it never has to be committed."""
        return os.environ.get("MATCHER_RERANKER_MODEL_PATH") or self.model_path


class ClassifierConfig(BaseModel):
    enabled: bool = True
    accept_threshold: float = 0.97
    reject_threshold: float = 0.03
    min_training_pairs: int = 500
    retrain_after_new_labels: int = 50


class Bm25Config(BaseModel):
    top_k: int = 10


class ScoringConfig(BaseModel):
    auto_match_threshold: float = 0.92
    auto_reject_threshold: float = 0.45
    review_threshold: float = 0.75
    max_review_queue: int = 50000


class AuditConfig(BaseModel):
    neighbor_top_k: int = 5
    neighbor_similarity_threshold: float = 0.80
    max_sweeps: int = 3


class GoQuota(BaseModel):
    requests: int
    window_hours: float = 5.0


class ModelPrice(BaseModel):
    input: float = 0.0
    output: float = 0.0


class AIConfig(BaseModel):
    enabled: bool = True
    # "anthropic" -> native Messages API (direct or Azure AI Foundry); "opencode" -> OpenAI-compatible.
    provider: str = "anthropic"
    base_url: str = "https://amien.services.ai.azure.com/anthropic/v1"
    # Second endpoint; unused by the anthropic provider but kept for the opencode backend.
    go_base_url: str = "https://opencode.ai/zen/go/v1"
    api_key_env: str = "ANTHROPIC_FOUNDRY_API_KEY"
    anthropic_version: str = "2023-06-01"
    max_output_tokens: int = 4096
    # "disabled" pins Opus 5's adaptive thinking off; "adaptive" restores the endpoint
    # default; "" omits the field entirely for backends that reject it.
    thinking: str = "disabled"
    budget_usd: float = 20.0
    batch_pairs: int = 8
    concurrency: int = 6
    request_timeout: float = 150.0
    max_retries: int = 4
    backoff_base_seconds: float = 5.0
    # 429 -> bench the model for this long, doubling per consecutive 429 up to MAX_COOLDOWN.
    cooldown_seconds: float = 150.0
    # Transport/5xx errors recover fast; they are not quota problems.
    failure_cooldown_seconds: float = 5.0
    circuit_breaker_failures: int = 6
    exact_promotion_confidence: float = 0.92
    family_confidence: float = 0.75
    tiers: dict = Field(default_factory=lambda: {"free": [], "go": [], "paid": []})
    go_quotas: dict = Field(default_factory=dict)
    prices: dict = Field(default_factory=dict)

    @property
    def api_key(self):
        return os.environ.get(self.api_key_env, "")

    def price_for(self, model):
        raw = self.prices.get(model) or {}
        return ModelPrice(**raw)

    def quota_for(self, model):
        raw = self.go_quotas.get(model)
        return GoQuota(**raw) if raw else None


class ReviewConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8090
    # How many pairs one reviewer is handed at a time, and how long they stay theirs.
    # The lease has to outlast a coffee break but not a reviewer who closes the tab and
    # never comes back, or their pairs are stranded until the run ends.
    lease_size: int = 25
    lease_minutes: int = 45


class Config(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)
    bm25: Bm25Config = Field(default_factory=Bm25Config)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)

    def resolve(self, relative_path):
        path = Path(relative_path)
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()

    @property
    def input_root(self):
        override = os.environ.get("MATCHER_INPUT_ROOT")
        return self.resolve(override or self.data.input_root)

    @property
    def output_root(self):
        return self.resolve(self.data.output_root)

    @property
    def project_root(self):
        return PROJECT_ROOT

    @property
    def state_db_path(self):
        return self.resolve(self.data.state_db)

    @property
    def cache_dir(self):
        return self.resolve(self.data.cache_dir)

    @property
    def logs_dir(self):
        return self.resolve(self.data.logs_dir)

    @property
    def budget_usd(self):
        override = os.environ.get("MATCHER_BUDGET_USD")
        if override:
            try:
                return float(override)
            except ValueError:
                pass
        return self.ai.budget_usd


def load_config(path=None):
    config_path = Path(path) if path else PROJECT_ROOT / "config" / "default.yaml"
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    else:
        raw = {}
    load_dotenv(PROJECT_ROOT / ".env")
    return Config(**raw)


def load_dotenv(path):
    """Minimal .env loader: KEY=VALUE lines, no quoting rules, never overrides existing env."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
