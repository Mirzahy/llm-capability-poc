"""Deterministic EXP-002 request selection; no model inference or training."""
from __future__ import annotations


def head_tail_content(content_ids: list[int], content_budget: int = 510) -> list[int]:
    """Keep all positions when they fit, otherwise two disjoint equal ends."""
    if content_budget <= 0 or content_budget % 2:
        raise ValueError("Head/tail requires a positive even content budget")
    if len(content_ids) <= content_budget:
        return list(content_ids)
    half = content_budget // 2
    return list(content_ids[:half]) + list(content_ids[-half:])


def encode_head_tail(tokenizer, text: str, max_length: int = 512) -> dict:
    """Use the exact DistilBERT single-sequence CLS/content/SEP convention.

    At max_length=512, content <=510 is unchanged; content >510 keeps255+255.
    No padding is performed here: the unchanged dynamic collator supplies it.
    """
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected exactly two DistilBERT single-sequence specials")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("Missing DistilBERT CLS/SEP IDs")
    content = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    selected = head_tail_content(content, max_length-2)
    ids = [tokenizer.cls_token_id] + selected + [tokenizer.sep_token_id]
    if len(ids) > max_length:
        raise ValueError("Sequence budget exceeded")
    output = {"input_ids": ids, "attention_mask": [1]*len(ids)}
    if "token_type_ids" in getattr(tokenizer, "model_input_names", []):
        output["token_type_ids"] = [0]*len(ids)
    return output
