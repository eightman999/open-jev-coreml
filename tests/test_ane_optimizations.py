"""Unit tests for ANE-native 4D ModernBERT rewrite and inference optimizations."""
import torch
from transformers import AutoConfig, AutoModel

from ane_model import ANEJevLite, is_modernbert_encoder
from td_data import encode, _tail_cache
from typed_schema import Question


class _DummyTok:
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 50) for c in text]


def test_encode_tail_cache_matches_uncached():
    """Cached inference tail produces identical tokens/positions and isolates mutations."""
    tok = _DummyTok()
    q = {
        "action": Question.choice("Pick one.", {"a": "alpha", "b": "beta"}),
        "ok": Question.noul("Is it ok?"),
    }
    _tail_cache.clear()
    row = {"id": "1", "state": "hello world", "questions": q, "gold": {}}
    first = encode(row, tok, 256, qid=3, lid=4, with_gold=False, slots="lead")
    second = encode(row, tok, 256, qid=3, lid=4, with_gold=False, slots="lead")
    uncached = encode(row, tok, 256, qid=3, lid=4, with_gold=True, slots="lead")

    assert first == second
    assert first["input_ids"] == uncached["input_ids"]
    assert first["label_pos"] == uncached["label_pos"]
    assert first["group"] == uncached["group"]
    assert first["labels"] == uncached["labels"]

    # Mutating returned lists must not corrupt cached entries
    first["qnames"].append("corrupted")
    first["labels"][0].append("corrupted")
    third = encode(row, tok, 256, qid=3, lid=4, with_gold=False, slots="lead")
    assert third == second


def test_ane_jevlite_matches_tiny_modernbert_fp32():
    """ANEJevLite matches ModernBERT token_logits across seq_lens and batch sizes."""
    torch.manual_seed(0)
    cfg = AutoConfig.for_model(
        "modernbert",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        local_attention=32,
        global_attn_every_n_layers=2,
        max_position_embeddings=512,
        pad_token_id=0,
    )

    class _TinyJevLite(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_config(cfg)
            self.score = torch.nn.Linear(cfg.hidden_size, 1)

        def token_logits(self, input_ids, attention_mask):
            h = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            return self.score(h).squeeze(-1)

    ref = _TinyJevLite().eval()
    assert is_modernbert_encoder(ref)

    for seq_len, batch_size, valid_lens in [
        (64, 1, [45]),
        (256, 1, [190]),
        (256, 2, [200, 130]),
    ]:
        ane = ANEJevLite(ref, seq_len=seq_len, block_size=64).eval()
        ids = torch.randint(5, 250, (batch_size, seq_len), dtype=torch.int32)
        att = torch.zeros((batch_size, seq_len), dtype=torch.int32)
        for bi, vl in enumerate(valid_lens):
            att[bi, :vl] = 1
        with torch.inference_mode():
            y_ref = ref.token_logits(ids.long(), att.long())
            y_ane = ane(ids, att)
        for bi, vl in enumerate(valid_lens):
            torch.testing.assert_close(
                y_ane[bi, :vl], y_ref[bi, :vl], rtol=1e-4, atol=1e-4
            )
