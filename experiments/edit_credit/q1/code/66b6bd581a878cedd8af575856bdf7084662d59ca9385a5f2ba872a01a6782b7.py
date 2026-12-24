import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_rows_kernel(
    idx_ptr, emb_ptr, out_ptr,
    seq_len, emb_dim,
    BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr,
):
    # gather each token's embedding row: out[t, :] = emb[idx[t], :]
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < seq_len
    idx = tl.load(idx_ptr + t_offs, mask=t_mask, other=0)

    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < emb_dim

    # idx[t] * emb_dim + e  -> [BLOCK_T, BLOCK_E]
    ptrs = idx[:, None] * emb_dim + e_offs[None, :]
    mask = t_mask[:, None] & e_mask[None, :]
    vals = tl.load(emb_ptr + ptrs, mask=mask, other=0.0)
    tl.store(out_ptr + t_offs[:, None] * emb_dim + e_offs[None, :], vals, mask=mask)


@triton.jit
def _linear_rows_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    seq_len, in_dim, hidden,
    BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out[t, h] = sum_k x[t, k] * w[h, k] + b[h]
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < seq_len
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden

    acc = tl.zeros([BLOCK_T, BLOCK_H], dtype=tl.float32)
    for k0 in range(0, in_dim, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < in_dim
        xv = tl.load(x_ptr + t_offs[:, None] * in_dim + k_offs[None, :],
                     mask=t_mask[:, None] & k_mask[None, :], other=0.0)
        wv = tl.load(w_ptr + h_offs[None, :] * in_dim + k_offs[:, None],
                     mask=k_mask[:, None] & h_mask[None, :], other=0.0)
        acc += tl.sum(xv[:, None, :] * wv[None, :, :], axis=1)

    bv = tl.load(b_ptr + h_offs, mask=h_mask, other=0.0)
    acc += bv[None, :]
    tl.store(out_ptr + t_offs[:, None] * hidden + h_offs[None, :], acc,
             mask=t_mask[:, None] & h_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        idx = x
        seq_len = idx.shape[0]
        in_dim = self.input_dim
        emb_dim = self.embedding_dim
        hidden = self.hidden_dim
        emb_w = self.embedding.weight  # [input_dim, emb_dim]
        w = self.linear.weight         # [hidden, in_dim]
        b = self.linear.bias           # [hidden]

        # gather rows -> [seq_len, emb_dim]
        emb_rows = torch.empty(seq_len, emb_dim, device=idx.device, dtype=emb_w.dtype)
        BT = 16
        BE = 64
        _gather_rows_kernel[(triton.cdiv(seq_len, BT),)](
            idx, emb_w, emb_rows, seq_len, emb_dim,
            BLOCK_T=BT, BLOCK_E=BE,
        )

        # linear over rows -> [seq_len, hidden]
        out = torch.empty(seq_len, hidden, device=idx.device, dtype=emb_w.dtype)
        BH = 16
        BK = 16
        _linear_rows_kernel[(triton.cdiv(seq_len, BT), triton.cdiv(hidden, BH))](
            emb_rows, w, b, out, seq_len, in_dim, hidden,
            BLOCK_T=BT, BLOCK_H=BH, BLOCK_K=BK,
        )
        return out
