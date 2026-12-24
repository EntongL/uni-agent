import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_sum_kernel(embedding, idx, out, n_rows, seq_len, emb_dim,
                        BLOCK_E: tl.constexpr):
    # out[r, e] = sum over s of embedding[idx[r, s], e]
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    e_mask = e < emb_dim
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for s in range(seq_len):
        idx_val = tl.load(idx + pid * seq_len + s)
        row = embedding + idx_val.to(tl.int64) * emb_dim
        acc += tl.load(row + e, mask=e_mask, other=0.0)
    tl.store(out + pid.to(tl.int64) * emb_dim + e, acc, mask=e_mask)


@triton.jit
def _linear_kernel(a, w, b, out, n_rows, in_dim, out_dim,
                   BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_o = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    i_mask = offs_i < n_rows
    o_mask = offs_o < out_dim
    acc = tl.zeros((BLOCK_I, BLOCK_O), dtype=tl.float32)
    for k in range(0, in_dim, BLOCK_I):
        koff = k + tl.arange(0, BLOCK_I)
        a_ptrs = a + offs_i[:, None].to(tl.int64) * in_dim + koff[None, :]
        a_tile = tl.load(a_ptrs, mask=(offs_i[:, None] < n_rows) & (koff[None, :] < in_dim), other=0.0)
        w_ptrs = w + koff[:, None].to(tl.int64) * out_dim + offs_o[None, :]
        w_tile = tl.load(w_ptrs, mask=(koff[:, None] < in_dim) & (o_mask[None, :]), other=0.0)
        acc += tl.dot(a_tile, w_tile)
    b_tile = tl.load(b + offs_o, mask=o_mask, other=0.0)
    acc += b_tile[None, :]
    out_ptrs = out + offs_i[:, None].to(tl.int64) * out_dim + offs_o[None, :]
    tl.store(out_ptrs, acc, mask=(i_mask[:, None]) & (o_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.embedding_weight = nn.Parameter(torch.empty(input_dim, embedding_dim))
        self.linear_weight = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.linear_bias = nn.Parameter(torch.empty(hidden_dim))
        self._inited = False

    def _init_weights(self):
        torch.nn.init.normal_(self.embedding_weight, std=0.02)
        n = self.input_dim
        std = (1.0 / n) ** 0.5
        torch.nn.init.uniform_(self.linear_weight, -std, std)
        torch.nn.init.uniform_(self.linear_bias, -std, std)

    def forward(self, x):
        if not self._inited:
            self._init_weights()
            self._inited = True

        emb_dim = self.embedding_dim
        in_dim = self.input_dim
        out_dim = self.hidden_dim
        emb = self.embedding_weight
        w = self.linear_weight
        b = self.linear_bias

        x = x.long()
        orig_ndim = x.dim()

        if x.dim() == 0:
            x = x.view(1)
        if x.dim() == 1:
            x2 = x.view(1, -1)
            squeeze_row = True
        else:
            x2 = x.reshape(x.shape[0], -1)
            squeeze_row = False

        n_rows = x2.shape[0]
        seq_len = x2.shape[1]

        summed = torch.empty(n_rows, emb_dim, device=x.device, dtype=emb.dtype)
        BLOCK_E = triton.next_power_of_2(emb_dim)
        _gather_sum_kernel[(n_rows,)](
            emb, x2, summed, n_rows, seq_len, emb_dim,
            BLOCK_E=BLOCK_E, num_warps=4,
        )

        out = torch.empty(n_rows, out_dim, device=x.device, dtype=emb.dtype)
        BLOCK_I = 16
        BLOCK_O = 16
        grid = (triton.cdiv(n_rows, BLOCK_I), triton.cdiv(out_dim, BLOCK_O))
        _linear_kernel[grid](
            summed, w, b, out, n_rows, in_dim, out_dim,
            BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O, num_warps=4,
        )

        if squeeze_row:
            out = out.view(out_dim)
        return out
