"""Token-policy tests only; no model is loaded or fitted."""
from pathlib import Path

import pytest
from capability_poc.truncation import head_tail_content, encode_head_tail


class PositionTokenizer:
    cls_token_id = 101
    sep_token_id = 102

    def num_special_tokens_to_add(self, pair=False):
        assert pair is False
        return 2

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False, "truncation": False, "verbose": False}
        return {"input_ids": list(range(int(text)))}


def test_short_and_empty_requests_have_no_overlap_or_duplication():
    for n in (0, 1, 100, 255, 509):
        result = encode_head_tail(PositionTokenizer(), str(n))
        assert result["input_ids"] == [101] + list(range(n)) + [102]
        assert result["attention_mask"] == [1]*(n+2)


def test_exactly_512_total_tokens_retains_all_content():
    result = encode_head_tail(PositionTokenizer(), "510")
    assert len(result["input_ids"]) == 512
    assert result["input_ids"][1:-1] == list(range(510))


def test_512_content_tokens_and_first_overflow_boundary():
    for n in (511, 512):
        ids = encode_head_tail(PositionTokenizer(), str(n))["input_ids"]
        assert len(ids) == 512
        assert ids[1:256] == list(range(255))
        assert ids[256:-1] == list(range(n-255, n))
        assert len(set(ids[1:-1])) == 510


def test_long_head_tail_boundaries_specials_and_determinism():
    tokenizer = PositionTokenizer()
    first = encode_head_tail(tokenizer, "900")
    assert first == encode_head_tail(tokenizer, "900")
    assert first["input_ids"] == [101] + list(range(255)) + list(range(645, 900)) + [102]
    assert first["attention_mask"] == [1]*512
    assert head_tail_content(list(range(900))) == list(range(255)) + list(range(645, 900))


@pytest.fixture(scope="module")
def real_tokenizer():
    from transformers import AutoTokenizer
    path = Path(__file__).resolve().parents[1] / "results/experiments/EXP-000_baseline/evidence/models/livecodebench/distilbert"
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def test_real_tokenizer_short_equals_original_and_special_ids(real_tokenizer):
    text = "Implement a function that sums all integers."
    new = encode_head_tail(real_tokenizer, text)
    old = real_tokenizer(text, truncation=True, max_length=512)
    assert new == old
    assert new["input_ids"][0] == real_tokenizer.cls_token_id
    assert new["input_ids"][-1] == real_tokenizer.sep_token_id


def test_real_exact_length_and_long_token_identity(real_tokenizer):
    for n in (510, 511, 700):
        text = "hello "*n
        content = real_tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        assert len(content) == n
        result = encode_head_tail(real_tokenizer, text)
        assert len(result["input_ids"]) == 512
        expected = content if n <= 510 else content[:255]+content[-255:]
        assert result["input_ids"][1:-1] == expected


def test_dynamic_padding_and_attention_masks(real_tokenizer):
    import torch
    from transformers import DataCollatorWithPadding
    requests = [encode_head_tail(real_tokenizer, "hello"), encode_head_tail(real_tokenizer, "hello "*20)]
    collator = DataCollatorWithPadding(real_tokenizer, pad_to_multiple_of=8)
    batch = collator(requests)
    assert batch["input_ids"].shape == (2, 24)
    for i, request in enumerate(requests):
        length = len(request["input_ids"])
        assert batch["input_ids"][i, :length].tolist() == request["input_ids"]
        assert torch.all(batch["attention_mask"][i, :length] == 1)
        assert torch.all(batch["attention_mask"][i, length:] == 0)
        assert torch.all(batch["input_ids"][i, length:] == real_tokenizer.pad_token_id)
