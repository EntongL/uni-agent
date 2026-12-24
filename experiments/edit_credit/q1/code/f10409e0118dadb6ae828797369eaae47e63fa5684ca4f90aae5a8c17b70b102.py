import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    indices_ptr,
    weight_ptr,
    add_ptr,
    out_ptr,
    N,
    D,
    RB: tl.constexpr,   # rows per row-tile
    RD: tl.constexpr,   # dims per d-tile
):
    pid_d = tl.program_id(0)
    pid_r = tl.program_id(1)

    d_offs = pid_d * RD + tl.arange(0, RD)
    dm = d_offs < D
    add = tl.load(add_ptr + d_offs, mask=dm)
    dvec = d_offs[None, :]

    r = pid_r * RB + tl.arange(0, RB)
    rm = r < N
    idx = tl.load(indices_ptr + r, mask=rm, other=0)
    w = tl.load(weight_ptr + idx[:, None] * D + dvec, mask=rm[:, None] & dm[None, :])
    out = w + add[None, :]
    tl.store(out_ptr + r[:, None] * D + dvec, out, mask=rm[:, None] & dm[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        D = self.embedding.weight.shape[1]
        out = torch.empty((B, S, D), device=x.device, dtype=self.embedding.weight.dtype)

        RB = 64
        RD = 16
        N = B * S
        grid = (triton.cdiv(D, RD), triton.cdiv(N, RB))
        _embedding_add_kernel[grid](
            indices,
            self.embedding.weight,
            self.add_value,
            out,
            N,
            D,
            RB=RB,
            RD=RD,
        )
        return out
