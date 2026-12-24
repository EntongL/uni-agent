import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_reduce_kernel(embedding, idx, out, n_tok, emb_dim,
                           BLOCK_E: tl.constexpr):
    # out[t] = sum over e of embedding[idx[t], e]
    # Each token's embedding vector is summed along the embedding dim.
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

        # Reference: emb_out = embedding(x); summed = emb_out.sum(dim=1);
        #            out = linear(summed)
        # sum(dim=1) reduces the embedding dimension (the last dim of the
        # embedding output), so:
        #   1-D input  x=[seq]     -> emb=[seq, emb] -> sum(dim=1) -> [seq]
        #   2-D input  x=[n, seq]  -> emb=[n, seq, emb] -> sum(dim=1) -> [n, emb]
        squeeze_row = (x.dim() == 1)
        if squeeze_row:
            x2 = x.view(1, -1)
        else:
            x2 = x.reshape(x.shape[0], -1)

        n_rows = x2.shape[0]
        seq_len = x2.shape[1]
        n_tok = n_rows * seq_len

        # Gather each token's embedding and sum over the embedding dim.
        flat_idx = x2.reshape(-1)
        tok_scalar = torch.empty(n_tok, device=x.device, dtype=emb.dtype)
        BLOCK_E = triton.next_power_of_2(emb_dim)
        _gather_reduce_kernel[(n_tok,)](
            emb, flat_idx, tok_scalar, n_tok, emb_dim,
            BLOCK_E=BLOCK_E, num_warps=4,
        )

        if squeeze_row:
            # 1-D: summed = [seq]
            a = tok_scalar.view(1, -1)
        else:
            # 2-D: summed = [n, seq]
            a = tok_scalar.view(n_rows, seq_len)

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
