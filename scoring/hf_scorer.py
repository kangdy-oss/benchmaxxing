"""HF transformers scorer: one forward pass per item, per-token logprobs."""

import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scoring.base import Scorer, resolve_context_token  # noqa: E402
from scoring.device_utils import resolve_device  # noqa: E402


def _byte_decoder() -> dict[str, int]:
    """GPT-2 byte-level BPE alphabet, inverted: one visible char -> one raw byte."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_SP_BYTE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def _sentencepiece_bytes(token_text: str) -> bytes:
    """SentencePiece piece -> raw bytes: "▁" marks a space, "<0xNN>" is a fallback byte."""
    m = _SP_BYTE.fullmatch(token_text)
    if m:
        return bytes([int(m.group(1), 16)])
    return token_text.replace("\u2581", " ").encode("utf-8")


class HFScorer(Scorer):
    supports_full_vocab_stats = True
    backend = "hf"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        if str(cfg.get("loader", "")).startswith("open_lm"):
            import open_lm.hf  # noqa: F401  registers "openlm" with the Auto classes

        self.device = resolve_device(cfg["device"])
        self.dtype = getattr(torch, cfg["dtype"])
        load_kwargs = {"revision": cfg["revision"]}
        if cfg.get("trust_remote_code"):
            load_kwargs["trust_remote_code"] = True

        # load_path: a local checkpoint scored under the name in model_id (e.g. DCLM-1B after
        # continued training); without it the weights come from the Hub at the pinned revision
        src = cfg.get("load_path", cfg["model_id"])
        self.tokenizer = AutoTokenizer.from_pretrained(src, **load_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(src, dtype=self.dtype, **load_kwargs)
        self.model.to(self.device).eval()

        if cfg.get("attn_impl") is not None:
            actual = getattr(self.model.config, "attn_name", None)
            if actual is not None and actual != cfg["attn_impl"]:
                raise ValueError(f"attn_impl mismatch: config {cfg['attn_impl']}, model {actual}")

        self.context_token, self.context_token_id = resolve_context_token(self.tokenizer, cfg)
        # Added tokens (e.g. GPT-NeoX whitespace runs) are literal strings, not
        # byte-level encoded, so they need their own decoding path.
        self.added_token_texts = set(self.tokenizer.get_added_vocab())
        if cfg["vocab_normalization"] != "len_tokenizer":
            raise ValueError(f"unsupported vocab_normalization: {cfg['vocab_normalization']}")
        self.n_real = len(self.tokenizer)
        self.byte_decoder = _byte_decoder()
        # "sentencepiece" (Llama-2 style) tokenizers mark spaces with "▁", fall back to
        # <0xNN> byte pieces, add BOS on their own and prefix a dummy space; every other
        # tokenizer here is GPT-2 byte-level BPE
        self.sentencepiece = cfg.get("tokenizer") == "sentencepiece"

    def _token_bytes(self, token_text: str) -> bytes:
        if token_text in self.added_token_texts:
            return token_text.encode("utf-8")
        if self.sentencepiece:
            return _sentencepiece_bytes(token_text)
        return bytes(self.byte_decoder[c] for c in token_text)

    def _tokenize(self, question: str):
        """Token ids, char offsets, token texts and raw bytes of the question alone."""
        # the context token is prepended by hand (one rule for every model), so a tokenizer
        # that adds BOS itself must not
        enc = self.tokenizer(question, return_offsets_mapping=True,
                             add_special_tokens=not self.sentencepiece)
        text_ids, offsets = enc["input_ids"], enc["offset_mapping"]
        token_texts = self.tokenizer.convert_ids_to_tokens(text_ids)
        token_bytes = [self._token_bytes(t) for t in token_texts]
        # SentencePiece's dummy prefix: a space before the first word that is not in the text
        if self.sentencepiece and token_bytes and token_bytes[0].startswith(b" ") and not question.startswith(" "):
            token_bytes[0] = token_bytes[0][1:]
        return text_ids, offsets, token_texts, token_bytes

    def score(self, items: Iterable[dict]) -> Iterator[dict]:
        for item in items:
            yield from self._score_one(item)

    def _score_one(self, item: dict) -> Iterator[dict]:
        question = item["question"]
        # Byte offsets come from the byte-level alphabet, not from char offsets: a
        # multi-byte char can be split across tokens, which makes char spans overlap.
        text_ids, offsets, token_texts, token_bytes = self._tokenize(question)
        assert b"".join(token_bytes) == question.encode("utf-8"), item["item_id"]

        ids = [self.context_token_id] + text_ids
        with torch.no_grad():
            logits = self.model(torch.tensor([ids], device=self.device)).logits[0]
        logits = logits[:, : self.n_real].float().cpu()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        vocab_mean = (probs * log_probs).sum(-1)
        vocab_var = (probs * (log_probs - vocab_mean.unsqueeze(-1)) ** 2).sum(-1)
        vocab_max = log_probs.max(-1).values
        # row i predicts text token i; ties with the target do not push its rank down
        n = len(text_ids)
        target_lp = log_probs[torch.arange(n), torch.tensor(text_ids)]
        target_rank = (log_probs[:n] > target_lp.unsqueeze(-1)).sum(-1) + 1

        common = {
            "model_id": self.cfg["model_id"],
            "revision": self.cfg["revision"],
            "backend": self.backend,
            "dtype": self.cfg["dtype"],
            "device_used": self.device,
            "prompt_view": self.cfg.get("prompt_view", "raw"),
            "benchmark": item["benchmark"],
            "item_id": item["item_id"],
        }
        yield {
            **common,
            "position": 0,
            "token_id": self.context_token_id,
            "token_text": self.context_token,
            "char_start": None,
            "char_end": None,
            "byte_start": None,
            "byte_end": None,
            "logprob": None,
            "is_scored": False,
            "vocab_logprob_mean": None,
            "vocab_logprob_var": None,
            "vocab_logprob_max": None,
            "target_rank": None,
        }

        byte_cursor = 0
        for i, token_id in enumerate(text_ids):
            n_bytes = len(token_bytes[i])
            char_start, char_end = offsets[i]
            prev = i  # logits row that predicts this token
            yield {
                **common,
                "position": i + 1,
                "token_id": token_id,
                "token_text": token_texts[i],
                "char_start": int(char_start),
                "char_end": int(char_end),
                "byte_start": byte_cursor,
                "byte_end": byte_cursor + n_bytes,
                "logprob": log_probs[prev, token_id].item(),
                "is_scored": True,
                "vocab_logprob_mean": vocab_mean[prev].item(),
                "vocab_logprob_var": vocab_var[prev].item(),
                "vocab_logprob_max": vocab_max[prev].item(),
                "target_rank": int(target_rank[prev]),
            }
            byte_cursor += n_bytes
