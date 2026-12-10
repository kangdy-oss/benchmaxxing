"""Scorer interface shared by backends."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from pathlib import Path

SCORER_VERSION = "1.1.0"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "runs"

# Per-token output columns; the order here is the Parquet column order.
COLUMNS = [
    "model_id",
    "revision",
    "backend",
    "dtype",
    "device_used",
    "prompt_view",
    "benchmark",
    "item_id",
    "position",
    "token_id",
    "token_text",
    "char_start",
    "char_end",
    "byte_start",
    "byte_end",
    "logprob",
    "is_scored",
    "vocab_logprob_mean",
    "vocab_logprob_var",
    "vocab_logprob_max",
    "target_rank",
]


# Column -> pandas dtype. Offsets and logprob columns are nullable: the context
# token has no source text and no logprob.
SCHEMA = {
    "model_id": "string",
    "revision": "string",
    "backend": "string",
    "dtype": "string",
    "device_used": "string",
    "prompt_view": "string",
    "benchmark": "string",
    "item_id": "string",
    "position": "int64",
    "token_id": "int64",
    "token_text": "string",
    "char_start": "Int64",
    "char_end": "Int64",
    "byte_start": "Int64",
    "byte_end": "Int64",
    "logprob": "float64",
    "is_scored": "bool",
    "vocab_logprob_mean": "float64",
    "vocab_logprob_var": "float64",
    # full-vocabulary max log-prob and the scored token's 1-based rank (1 + number of
    # tokens with a strictly higher log-prob): the proxy-grid core metrics need them
    "vocab_logprob_max": "float64",
    "target_rank": "Int64",
}


def results_path(model_id: str, benchmark: str, prompt_view: str) -> Path:
    slug = model_id.replace("/", "_")
    return RESULTS_DIR / f"{slug}__{benchmark}__{prompt_view}.parquet"


class Scorer(ABC):
    """Produces one record per token for each item."""

    #: whether this backend can report full-vocabulary log-prob mean/variance (Min-K%++)
    supports_full_vocab_stats: bool = False

    @abstractmethod
    def score(self, items: Iterable[dict]) -> Iterator[dict]:
        """Yield per-token records with the columns in COLUMNS.

        Each item is a dict with at least item_id, question and benchmark.
        """


def resolve_context_token(tokenizer, cfg: dict) -> tuple[str, int]:
    """Context token rule: the model's BOS if it defines one, else its end-of-document token."""
    if cfg.get("context_token_id") is not None:
        token_id = cfg["context_token_id"]
    elif tokenizer.bos_token_id is not None:
        token_id = tokenizer.bos_token_id
    else:
        token_id = tokenizer.eos_token_id
    if token_id is None:
        raise ValueError("no context token: tokenizer defines neither BOS nor EOS")
    return tokenizer.convert_ids_to_tokens(token_id), token_id
