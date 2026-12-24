import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_linear_kernel(
    embedding, idx, w, b, out,
    n_rows, seq_len, in_dim, out_dim, emb_dim,
    BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_E: tl.constexpr,
):
    # Fused single kernel:
    #   summed[r, k] = sum_e embedding[idx[r, k], e]
    #   out[r, o]    = sum_k summed[r, k] * w[k, o] + b[o]
    pid_i = tl.program_id(0)
    pid_o = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    i_mask = offs_i < n_rows
    o_mask = offs_o < out_dim

    acc = tl.zeros((BLOCK_I, BLOCK_O), dtype=tl.float32)
    for k in range(0, in_dim):
        # gather the embedding row for each token at position k
        idx_val = tl.load(idx + offs_i.to(tl.int64) * seq_len + k,
                          mask=i_mask, other=0)
        e = tl.arange(0, BLOCK_E)
        e_mask = e < emb_dim
        emb_ptrs = embedding + idx_val.to(tl.int64)[:, None] * emb_dim + e[None, :]
        emb_tile = tl.load(emb_ptrs, mask=i_mask[:, None] & e_mask[None, :], other=0.0)
        # sum over the embedding dim -> [BLOCK_I]
        s = tl.sum(emb_tile, axis=1).to(tl.float32)
        # outer product with the w[k, o] row -> [BLOCK_I, BLOCK_O]
        w_row = tl.load(w + k * out_dim + offs_o, mask=o_mask, other=0.0)
        acc += s[:, None] * w_row[None, :]

    b_tile = tl.load(b + offs_o, mask=o_mask, other=0.0)
    acc += b_tile[None, :]
    out_ptrs = out + offs_i[:, None].to(tl.int64) * out_dim + offs_o[None, :]
    tl.store(out_ptrs, acc, mask=i_mask[:, None] & o_mask[None, :])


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
        # sum(dim=1) reduces the embedding dimension (last dim of embedding
        # output), so:
        #   1-D input  x=[seq]     -> emb=[seq, emb]      -> [seq]
        #   2-D input  x=[n, seq]  -> emb=[n, seq, emb]   -> [n, emb]
        squeeze_row = (x.dim() == 1)
        if squeeze_row:
            x2 = x.view(1, -1)
        else:
            x2 = x.reshape(x.shape[0], -1)

        n_rows = x2.shape[0]
        seq_len = x2.shape[1]
        flat_idx = x2.reshape(-1)

        out = torch.empty(n_rows, out_dim, device=x.device, dtype=emb.dtype)
        BLOCK_I = 16
        BLOCK_O = 16
        BLOCK_E = triton.next_power_of_2(emb_dim)
        grid = (triton.cdiv(n_rows, BLOCK_I), triton.cdiv(out_dim, BLOCK_O))
        _embed_linear_kernel[grid](
            emb, flat_idx, w, b, out,
            n_rows, seq_len, in_dim, out_dim, emb_dim,
            BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O, BLOCK_E=BLOCK_E, num_warps=4,
        )

        if squeeze_row:
            out = out.view(out_dim)
        return out
