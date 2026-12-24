import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(
    x_ptr,            # int64 [B, S] token indices
    w_ptr,            # fp32 [N, D] embedding weight table
    out_ptr,          # fp32 [B, D] result
    S,                # seq_length (scalar)
    D,                # embedding_dim (scalar)
    inv_S,            # 1.0 / S precomputed fp32 scalar
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # Each program computes one output row b over a tile of D columns:
    #   out[b, d] = (1/S) * sum_{s in [0,S)} w[x[b, s], d]
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    x_row_base = x_ptr + pid_b * S
    s_base = tl.arange(0, BLOCK_S)

    for s0 in tl.range(0, S, BLOCK_S):
        s_offs = s0 + s_base
        s_mask = s_offs < S
        idx = tl.load(x_row_base + s_offs, mask=s_mask, other=0)  # [BLOCK_S] int64
        # gather 2D block [BLOCK_S, BLOCK_D]: element (i, j) = w[idx[i], d_offs[j]]
        row_ptrs = idx.to(tl.int64)[:, None] * D
        ptrs = w_ptr + row_ptrs + d_offs[None, :]
        vals = tl.load(ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0)
        acc += tl.sum(vals, axis=0)

    acc = acc * inv_S
    out_ptrs = out_ptr + pid_b * D + d_offs
    tl.store(out_ptrs, acc, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        # Mirror reference submodule/param naming so evaluator weight transfer
        # (state_dict key "embedding.weight") lines up exactly.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = int(num_embeddings)
        self._embedding_dim = int(embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        w = self.embedding.weight  # fp32 [N, D]
        B, S = int(x.shape[0]), int(x.shape[1])
        D = int(w.shape[1])

        out = torch.empty((B, D), dtype=w.dtype, device=x.device)

        BLOCK_D = 128
        BLOCK_S = max(1, min(triton.next_power_of_2(S), 128))

        grid = (B, triton.cdiv(D, BLOCK_D))
        _emb_mean_kernel[grid](
            x, w, out,
            S, D, 1.0 / float(S),
            BLOCK_D=BLOCK_D, BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        return out
