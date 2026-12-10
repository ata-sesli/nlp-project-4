"""D3: LSTM encoder-decoder with Bahdanau (additive) attention, trained from scratch.

One model for both directions: the source starts with a target-language tag (<2tr> or <2uz>), as in
Google's multilingual NMT (Johnson et al., 2017). Uzbek and Turkish share one SentencePiece vocabulary,
and the encoder input, decoder input and output layer share one embedding matrix.

Bahdanau et al. (2015) ordering at every decoder step t:
  1. attention query = decoder state s_{t-1} (top layer);  e_ti = v^T tanh(W_q s_{t-1} + W_k h_i)
  2. context c_t = sum_i softmax(e_t)_i h_i   (padding positions masked out)
  3. new state s_t = LSTM([embed(y_{t-1}); c_t], s_{t-1})
  4. deep output o_t = tanh(W_o [s_t; c_t; embed(y_{t-1})]); logits = o_t E^T + b
Encoder: 2-layer bidirectional LSTM; the decoder's first state comes from the encoder's last states.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BahdanauAttention(nn.Module):
    def __init__(self, query_dim: int, key_dim: int, attn_dim: int):
        super().__init__()
        self.w_q = nn.Linear(query_dim, attn_dim, bias=False)
        self.w_k = nn.Linear(key_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, enc_out: torch.Tensor) -> torch.Tensor:
        return self.w_k(enc_out)                                    # (B, S, A), once per sentence

    def forward(self, query, keys, values, mask):
        scores = self.v(torch.tanh(keys + self.w_q(query).unsqueeze(1))).squeeze(-1)   # (B, S)
        scores = scores.float().masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1).to(values.dtype), values).squeeze(1)  # (B, 2H)
        return context, weights


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 512, enc_hidden: int = 512, enc_layers: int = 2,
                 dec_hidden: int = 1024, dec_layers: int = 2, attn_dim: int = 512, dropout: float = 0.3,
                 pad_id: int = 0):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, emb=emb, enc_hidden=enc_hidden, enc_layers=enc_layers,
                           dec_hidden=dec_hidden, dec_layers=dec_layers, attn_dim=attn_dim, dropout=dropout,
                           pad_id=pad_id)
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=pad_id)
        self.encoder = nn.LSTM(emb, enc_hidden, enc_layers, batch_first=True, bidirectional=True,
                               dropout=dropout if enc_layers > 1 else 0.0)
        self.bridge_h = nn.Linear(2 * enc_hidden, dec_hidden)
        self.bridge_c = nn.Linear(2 * enc_hidden, dec_hidden)
        self.attention = BahdanauAttention(dec_hidden, 2 * enc_hidden, attn_dim)
        self.cells = nn.ModuleList([nn.LSTMCell(emb + 2 * enc_hidden if i == 0 else dec_hidden, dec_hidden)
                                    for i in range(dec_layers)])
        self.deep_out = nn.Linear(dec_hidden + 2 * enc_hidden + emb, emb)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.embed.weight, mean=0.0, std=emb ** -0.5)
        with torch.no_grad():
            self.embed.weight[pad_id].zero_()

    # ------------------------------------------------------------------ encoder
    def encode(self, src: torch.Tensor, src_lens: torch.Tensor):
        x = self.drop(self.embed(src))
        packed = pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.encoder(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h_last = torch.cat([h[-2], h[-1]], dim=-1)                  # last layer, forward + backward
        c_last = torch.cat([c[-2], c[-1]], dim=-1)
        h0, c0 = torch.tanh(self.bridge_h(h_last)), self.bridge_c(c_last)
        state = [(h0, c0) for _ in self.cells]
        mask = src != self.pad_id
        return out, self.attention.project_keys(out), mask, state

    # ------------------------------------------------------------------ one decoder step
    def step(self, y_prev, state, enc_out, keys, mask):
        e = self.drop(self.embed(y_prev))                            # (B, E)
        context, weights = self.attention(state[-1][0], keys, enc_out, mask)
        x = torch.cat([e, context.to(e.dtype)], dim=-1)
        new_state = []
        for i, cell in enumerate(self.cells):
            h, c = cell(x, state[i])
            new_state.append((h, c))
            x = self.drop(h) if i < len(self.cells) - 1 else h
        o = torch.tanh(self.deep_out(torch.cat([self.drop(x), context.to(x.dtype), e], dim=-1)))
        return o, new_state, weights

    def logits(self, o: torch.Tensor) -> torch.Tensor:
        return F.linear(self.drop(o), self.embed.weight, self.out_bias)   # tied output layer

    def forward(self, src, src_lens, tgt_in):
        """Teacher forcing: the gold previous token is fed at every step."""
        enc_out, keys, mask, state = self.encode(src, src_lens)
        outs = []
        for t in range(tgt_in.size(1)):
            o, state, _ = self.step(tgt_in[:, t], state, enc_out, keys, mask)
            outs.append(o)
        return self.logits(torch.stack(outs, dim=1))                  # (B, T, V)

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def greedy(self, src, src_lens, bos_id: int, eos_id: int, max_len: int = 200) -> list[list[int]]:
        enc_out, keys, mask, state = self.encode(src, src_lens)
        y = torch.full((src.size(0),), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        out = []
        for _ in range(max_len):
            o, state, _ = self.step(y, state, enc_out, keys, mask)
            y = self.logits(o).argmax(-1)
            out.append(y)
            done |= y == eos_id
            if bool(done.all()):
                break
        seqs = torch.stack(out, 1).tolist()
        return [s[: s.index(eos_id)] if eos_id in s else s for s in seqs]

    @torch.no_grad()
    def beam_search(self, src_ids: list[int], bos_id: int, eos_id: int, beam: int = 4, max_len: int = 200,
                    alpha: float = 0.6) -> tuple[list[int], bool]:
        """One sentence. Score = log-probability / ((5 + length) / 6) ** alpha (GNMT length penalty).
        Returns (tokens, hit_max_len)."""
        device = self.embed.weight.device
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        enc_out, keys, mask, state = self.encode(src, torch.tensor([len(src_ids)]))
        tokens = [[bos_id]]
        scores = torch.zeros(1, device=device)
        finished: list[tuple[float, list[int]]] = []
        lp = lambda n: ((5.0 + n) / 6.0) ** alpha
        for t in range(max_len):
            k = len(tokens)
            y = torch.tensor([s[-1] for s in tokens], dtype=torch.long, device=device)
            ex = lambda z: z.expand(k, *z.shape[1:])
            o, state, _ = self.step(y, state, ex(enc_out), ex(keys), ex(mask))
            logp = torch.log_softmax(self.logits(o).float(), dim=-1)           # (k, V)
            cand = (scores[:, None] + logp).view(-1)
            top_s, top_i = cand.topk(min(2 * beam, cand.numel()))
            vocab = logp.size(1)
            new_tokens, new_scores, origin = [], [], []
            for s, i in zip(top_s.tolist(), top_i.tolist()):
                b, tok = divmod(i, vocab)
                if tok == eos_id:
                    finished.append((s / lp(len(tokens[b])), tokens[b][1:]))
                else:
                    new_tokens.append(tokens[b] + [tok])
                    new_scores.append(s)
                    origin.append(b)
                if len(new_tokens) == beam:
                    break
            best_live = max(new_scores) / lp(max_len) if new_scores and alpha > 0 else (max(new_scores) if new_scores else None)
            if len(finished) >= beam and (best_live is None or max(f[0] for f in finished) >= best_live):
                break
            if not new_tokens:
                break
            idx = torch.tensor(origin, device=device)
            state = [(h.index_select(0, idx), c.index_select(0, idx)) for h, c in state]
            tokens, scores = new_tokens, torch.tensor(new_scores, device=device)
        if finished:
            return max(finished, key=lambda f: f[0])[1], False
        best = int(torch.argmax(scores))
        return tokens[best][1:], True


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
