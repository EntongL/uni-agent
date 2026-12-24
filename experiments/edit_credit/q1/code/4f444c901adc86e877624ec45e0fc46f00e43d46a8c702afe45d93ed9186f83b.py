import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_sum_kernel(embedding, idx, out, n_idx, emb_dim,
                        BLOCK_E: tl.constexpr):
    # Each program handles one output row (one index), gathering the
    # corresponding embedding vector.
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    e_mask = e < emb_dim
    idx_val = tl.load(idx + pid)
    row = embedding + idx_val.to(tl.int64) * emb_dim
    val = tl.load(row + e, mask=e_mask, other=0.0)
    tl.store(out + pid.to(tl.int64) * emb_dim + e, val, mask=e_mask)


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

        x = x.long()
        emb_dim = self.embedding_dim
        in_dim = self.input_dim
        out_dim = self.hidden_dim

        emb = self.embedding_weight
        w = self.linear_weight
        b = self.linear_bias

        if x.dim() == 1:
            # nn.Embedding: input indices -> [n_idx, emb_dim]
            n_idx = x.numel()
            emb_out = torch.empty(n_idx, emb_dim, device=x.device, dtype=emb.dtype)
            BLOCK_E = triton.next_power_of_2(emb_dim)
            _gather_sum_kernel[(n_idx,)](
                emb, x, emb_out, n_idx, emb_dim,
                BLOCK_E=BLOCK_E, num_warps=4,
            )
            n_rows = n_idx
            a = emb_out
        else:
            # [n_rows, seq_len]: gather each token then sum over seq dim
            n_rows = x.shape[0]
            seq_len = x.shape[1]
            flat_idx = x.reshape(-1)
            n_tok = flat_idx.numel()
            emb_out = torch.empty(n_tok, emb_dim, device=x.device, dtype=emb.dtype)
            BLOCK_E = triton.next_power_of_2(emb_dim)
            _gather_sum_kernel[(n_tok,)](
                emb, flat_idx, emb_out, n_tok, emb_dim,
                BLOCK_E=BLOCK_E, num_warps=4,
            )
            a = emb_out.view(n_rows, seq_len, emb_dim).sum(dim=1)
            n_rows = n_rows

        out = torch.empty(n_rows, out_dim, device=x.device, dtype=emb.dtype)
        BLOCK_I = 16
        BLOCK_O = 16
        grid = (triton.cdiv(n_rows, BLOCK_I), triton.cdiv(out_dim, BLOCK_O))
        _linear_kernel[grid](
            a, w, b, out, n_rows, in_dim, out_dim,
            BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O, num_warps=4,
        )
        return out
