import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    num_embeddings,
    E,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    v = tl.minimum(tl.maximum(x, clamp_min), clamp_max)

    # Reproduce torch.long (C++ cast) = truncate toward zero, but do it with
    # integer arithmetic so it does not depend on the backend's float->int
    # rounding (which truncates -0.5 to -1 on this device).  Offset by a large
    # constant so the operand is non-negative; integer division then floors,
    # which equals truncation-toward-zero for the original value:
    #   v=-0.5 -> 0, v=+0.5 -> 0, |v|<0.5 -> 0  (all in-bounds rows).
    off = tl.where(v >= 0.0, (v + 1e7).to(tl.int32), (1e7 - v).to(tl.int32))
    idx = tl.where(v >= 0.0, off - 10000000, 10000000 - off)
    idx = tl.minimum(tl.maximum(idx, 0), num_embeddings - 1)

    e_offs = tl.arange(0, BLOCK_E)
    w = tl.load(w_ptr + idx[:, None] * E + e_offs[None, :])
    tl.store(out_ptr + offs[:, None] * E + e_offs[None, :], w)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        N = x.numel()
        E = self.embedding_dim
        out = torch.empty((N, E), device=x.device, dtype=weight.dtype)

        BLOCK_SIZE = 128
        BLOCK_E = triton.next_power_of_2(E)
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_embedding_kernel[grid](
            x,
            weight,
            out,
            self.clamp_min,
            self.clamp_max,
            self.num_embeddings,
            E,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_E=BLOCK_E,
        )
        return out.reshape(x.shape + (E,))
