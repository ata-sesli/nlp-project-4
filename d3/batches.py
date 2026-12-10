"""Turn the cleaned parallel text into tagged id sequences and token-based batches."""
from __future__ import annotations

import random

import torch

TAGS = {"tr": "<2tr>", "uz": "<2uz>"}
DIRECTIONS = {"uz-tr": ("uz", "tr"), "tr-uz": ("tr", "uz")}


def load_spm(path: str):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=path)
    return sp


def tag_id(sp, tgt_lang: str) -> int:
    i = sp.piece_to_id(TAGS[tgt_lang])
    if i == sp.unk_id():
        raise ValueError(f"tag {TAGS[tgt_lang]} missing from the SentencePiece model")
    return i


def encode_sources(sp, lines: list[str], tgt_lang: str) -> list[list[int]]:
    tag = tag_id(sp, tgt_lang)
    return [[tag] + ids + [sp.eos_id()] for ids in sp.encode(lines)]


def encode_targets(sp, lines: list[str]) -> list[list[int]]:
    return [ids + [sp.eos_id()] for ids in sp.encode(lines)]


def build_examples(sp, uz: list[str], tr: list[str], max_len: int):
    """Both directions from every pair. Returns (examples, skipped_too_long)."""
    examples, skipped = [], 0
    text = {"uz": uz, "tr": tr}
    for direction, (s, t) in DIRECTIONS.items():
        src = encode_sources(sp, text[s], t)
        tgt = encode_targets(sp, text[t])
        for a, b in zip(src, tgt):
            if len(a) > max_len or len(b) > max_len:
                skipped += 1
                continue
            examples.append((a, b))
    return examples, skipped


def token_batches(examples, max_tokens: int, seed: int, shuffle: bool = True):
    """Group sentences of similar length; each batch holds about max_tokens padded tokens."""
    order = list(range(len(examples)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    # sort inside large chunks so that batches mix a little between epochs
    chunk = 100 * 1000
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lambda i: (len(examples[i][0]), len(examples[i][1])))
        cur, longest = [], 0
        for i in part:
            n = max(len(examples[i][0]), len(examples[i][1]) + 1)
            if cur and max(longest, n) * (len(cur) + 1) > max_tokens:
                batches.append(cur)
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, n)
        if cur:
            batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(examples, idx: list[int], bos_id: int, pad_id: int = 0):
    src = [examples[i][0] for i in idx]
    tgt = [examples[i][1] for i in idx]
    s_len = max(map(len, src))
    t_len = max(map(len, tgt))
    S = torch.full((len(idx), s_len), pad_id, dtype=torch.long)
    T_in = torch.full((len(idx), t_len), pad_id, dtype=torch.long)
    T_out = torch.full((len(idx), t_len), pad_id, dtype=torch.long)
    for k, (a, b) in enumerate(zip(src, tgt)):
        S[k, : len(a)] = torch.tensor(a)
        T_in[k, 0] = bos_id
        T_in[k, 1: len(b)] = torch.tensor(b[:-1])
        T_out[k, : len(b)] = torch.tensor(b)
    lens = torch.tensor([len(a) for a in src])
    return S, lens, T_in, T_out
