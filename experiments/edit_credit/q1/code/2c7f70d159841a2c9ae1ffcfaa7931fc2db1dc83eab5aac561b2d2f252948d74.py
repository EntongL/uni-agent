import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_add_kernel(
    embed_ptr,      # [E, D]
    idx_ptr,        # [B]
    param_ptr,      # [P, D]
    out_ptr,        # [B, D]
    D,              # embedding_dim
    B,              # batch size (num rows)
    P,              # number of params
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_d = tl.arange(0, BLOCK_D)

    b_mask = offs_b < B

    # index gather: out[b, d] = embed[idx[b], d]
    idx = tl.load(idx_ptr + offs_b, mask=b_mask, other=0)
    row_ptrs = embed_ptr + idx[:, None] * D + offs_d[None, :]
    acc = tl.load(row_ptrs, mask=b_mask[:, None], other=0.0)

    # accumulate the P parameter vectors (each [D]) broadcast across all rows
    for p in tl.range(0, P):
        pv = tl.load(param_ptr + p * D + offs_d)
        acc += pv[None, :]

    out_ptrs = out_ptr + offs_b[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, acc, mask=b_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.param_dict = nn.ParameterDict(param_dict)
        self._D = embedding_dim
        self._P = len(param_dict)

    def forward(self, x):
        x = x.reshape(-1)
        B = x.shape[0]
        D = self._D
        P = self._P
        dev = x.device

        embed_w = self.embedding.weight  # [E, D]
        params = torch.stack([self.param_dict[n] for n in self.param_dict.keys()]).contiguous()  # [P, D]

        out = torch.empty((B, D), device=dev, dtype=embed_w.dtype)

        BLOCK_D = triton.next_power_of_2(max(1, D))
        BLOCK_B = 16
        grid = (triton.cdiv(B, BLOCK_B),)
        _embed_add_kernel[grid](
            embed_w, x, params, out,
            D, B, P,
            BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D,
        )
        return out
