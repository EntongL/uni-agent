import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_sum_kernel(
    idx_ptr, emb_ptr, out_ptr,
    seq_len, emb_dim,
    BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr,
):
    # one program per embedding-dim block; sums over sequence
    pid_e = tl.program_id(0)
    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < emb_dim

    s_offs = tl.arange(0, BLOCK_S)
    s_mask = s_offs < seq_len
    idx = tl.load(idx_ptr + s_offs, mask=s_mask, other=0)

    acc = tl.zeros([BLOCK_E], dtype=tl.float32)
    for s in tl.static_range(BLOCK_S):
        if s < seq_len:
            i = tl.load(idx_ptr + s)
            row = i * emb_dim
            vals = tl.load(emb_ptr + row + e_offs, mask=e_mask, other=0.0)
            acc += vals

    tl.store(out_ptr + e_offs, acc, mask=e_mask)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    hidden,
    BLOCK_K: tl.constexpr, BLOCK_H: tl.constexpr,
):
    # single row input [1, K], output [1, H]
    pid_h = tl.program_id(0)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k0 in range(0, hidden, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < hidden
        xv = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0)
        # w is [hidden, hidden] row-major: w[h, k]
        wv = tl.load(w_ptr + h_offs[:, None] * hidden + k_offs[None, :],
                     mask=h_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(wv * xv[None, :], axis=1)

    bv = tl.load(b_ptr + h_offs, mask=h_mask, other=0.0)
    acc += bv
    tl.store(out_ptr + h_offs, acc, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # mirror reference parameters so state_dict/device move works
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        idx = x
        seq_len = idx.shape[0]
        emb_dim = self.embedding_dim
        hidden = self.hidden_dim
        emb_w = self.embedding.weight  # [input_dim, emb_dim]
        w = self.linear.weight         # [hidden, input_dim]
        b = self.linear.bias           # [hidden]

        # gather+sum -> [emb_dim]
        sum_buf = torch.empty(emb_dim, device=idx.device, dtype=emb_w.dtype)
        BLOCK_S = 16
        BLOCK_E = 64
        grid_e = triton.cdiv(emb_dim, BLOCK_E)
        _gather_sum_kernel[(grid_e,)](
            idx, emb_w, sum_buf, seq_len, emb_dim,
            BLOCK_S=BLOCK_S, BLOCK_E=BLOCK_E,
        )

        out = torch.empty(1, hidden, device=idx.device, dtype=emb_w.dtype)
        BLOCK_K = 64
        BLOCK_H = 64
        grid_h = triton.cdiv(hidden, BLOCK_H)
        _linear_kernel[(grid_h,)](
            sum_buf, w, b, out, hidden,
            BLOCK_K=BLOCK_K, BLOCK_H=BLOCK_H,
        )
        return out
