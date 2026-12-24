import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_sum_linear_kernel(
    idx_ptr, emb_ptr, w_ptr, b_ptr, out_ptr,
    seq_len, in_dim, hidden,
    BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_H: tl.constexpr,
):
    # Fused embedding lookup + sequence-sum + linear, in a single launch.
    # out[1, h] = sum_k W[h, k] * (sum_s EMB[idx[s], k]) + b[h]
    # The embedding output width equals in_dim (input_dim), which is also the
    # nn.Linear in_features.
    pid = tl.program_id(0)

    h_offs = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden

    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < in_dim

    s_offs = tl.arange(0, BLOCK_S)
    s_mask = s_offs < seq_len

    # Gather and sum the selected embedding rows -> x[e] (one shared row)
    x = tl.zeros([BLOCK_E], dtype=tl.float32)
    for s in tl.static_range(BLOCK_S):
        if s < seq_len:
            i = tl.load(idx_ptr + s)
            vals = tl.load(emb_ptr + i * in_dim + e_offs, mask=e_mask, other=0.0)
            x += vals.to(tl.float32)

    # Linear: y[h] = sum_e W[h, e] * x[e] + b[h]
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for e0 in range(0, in_dim, BLOCK_E):
        e0_offs = e0 + e_offs
        m = e0_offs < in_dim
        w = tl.load(w_ptr + h_offs[:, None] * in_dim + e0_offs[None, :],
                    mask=h_mask[:, None] & m[None, :], other=0.0)
        xv = tl.where(m, x, 0.0)
        acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)

    bv = tl.load(b_ptr + h_offs, mask=h_mask, other=0.0)
    acc += bv.to(tl.float32)

    tl.store(out_ptr + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # Mirror the reference parameters so state_dict / device moves work.
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        idx = x
        seq_len = idx.shape[0]
        in_dim = self.input_dim      # embedding output width == linear in_features
        hidden = self.hidden_dim

        emb_w = self.embedding.weight   # [input_dim, in_dim]
        w = self.linear.weight          # [hidden, input_dim]
        b = self.linear.bias            # [hidden]

        out = torch.empty(1, hidden, device=idx.device, dtype=emb_w.dtype)

        BLOCK_S = 16
        BLOCK_E = 64
        BLOCK_H = 64
        grid = (triton.cdiv(hidden, BLOCK_H),)

        _embed_sum_linear_kernel[grid](
            idx, emb_w, w, b, out,
            seq_len, in_dim, hidden,
            BLOCK_S=BLOCK_S, BLOCK_E=BLOCK_E, BLOCK_H=BLOCK_H,
        )
        return out
