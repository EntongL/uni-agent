import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_reduce_kernel(embedding, idx, out, n_idx, emb_dim,
                           BLOCK_E: tl.constexpr):
    # out[r] = sum over e of embedding[idx[r], e]
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    e_mask = e < emb_dim
    idx_val = tl.load(idx + pid)
    row = embedding + idx_val.to(tl.int64) * emb_dim
    val = tl.load(row + e, mask=e_mask, other=0.0)
    tl.store(out + pid, tl.sum(val, axis=0))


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
        # Mirror the reference's parameter names so the harness can copy
        # the reference's state_dict into this module.
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        emb_dim = self.embedding_dim
        in_dim = self.input_dim
        out_dim = self.hidden_dim
        emb = self.embedding.weight
        w = self.linear.weight
        b = self.linear.bias

        x = x.long()

        if x.dim() == 0:
            x = x.view(1)
        if x.dim() == 1:
            x2 = x.view(1, -1)
            squeeze_row = True
        else:
            x2 = x.reshape(x.shape[0], -1)
            squeeze_row = False

        # Reference: emb = embedding(x)  -> [..., seq, emb_dim]
        #            summed = emb.sum(dim=1)  -> reduces the LAST-but... dim
        # For 2-D x=[n, seq]: emb=[n, seq, emb], sum(dim=1) -> [n, emb]
        # For 1-D x=[seq]:    emb=[seq, emb],    sum(dim=1) -> [seq]  (1-D)
        n_rows = x2.shape[0]
        seq_len = x2.shape[1]

        # Compute per-index embedding sums. We need the sum over the
        # "dim=1" of the embedding output.
        # For 1-D input the embedding output is [seq, emb]; sum(dim=1) -> [seq].
        # For 2-D input the embedding output is [n, seq, emb]; sum(dim=1) -> [n, emb].
        if x.dim() == 1 or x2.dim() == 2 and x.dim() == 1:
            # 1-D path: each index -> scalar sum of its embedding vector
            n_idx = x2.numel()
            summed = torch.empty(n_idx, device=x.device, dtype=emb.dtype)
            BLOCK_E = triton.next_power_of_2(emb_dim)
            _gather_reduce_kernel[(n_idx,)](
                emb, x2, summed, n_idx, emb_dim,
                BLOCK_E=BLOCK_E, num_warps=4,
            )
            a = summed
            n_rows = n_idx
        else:
            # 2-D path: emb=[n, seq, emb], sum over seq -> [n, emb]
            flat_idx = x2.reshape(-1)
            n_tok = flat_idx.numel()
            tok_emb = torch.empty(n_tok, emb_dim, device=x.device, dtype=emb.dtype)
            BLOCK_E = triton.next_power_of_2(emb_dim)
            _gather_reduce_kernel[(n_tok,)](
                emb, flat_idx, tok_emb, n_tok, emb_dim,
                BLOCK_E=BLOCK_E, num_warps=4,
            )
            a = tok_emb.view(n_rows, seq_len, emb_dim).sum(dim=1)
            n_rows = n_rows

        out = torch.empty(n_rows, out_dim, device=x.device, dtype=emb.dtype)
        BLOCK_I = 16
        BLOCK_O = 16
        grid = (triton.cdiv(n_rows, BLOCK_I), triton.cdiv(out_dim, BLOCK_O))
        _linear_kernel[grid](
            a, w, b, out, n_rows, in_dim, out_dim,
            BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O, num_warps=4,
        )

        if squeeze_row:
            out = out.view(out_dim)
        return out
