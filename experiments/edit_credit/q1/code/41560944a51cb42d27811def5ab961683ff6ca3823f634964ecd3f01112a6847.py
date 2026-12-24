import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                        N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    a = tl.load(x1_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(a * b, axis=0)
    na = tl.sqrt(tl.sum(a * a, axis=0))
    nb = tl.sqrt(tl.sum(b * b, axis=0))

    denom = na * nb
    # avoid divide-by-zero (matches F.cosine_similarity behavior for zero vectors)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    sim = tl.maximum(sim, 0.0)

    tl.store(out_ptr + row, sim.to(x1_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B, N = x1.shape
        out = torch.empty((B,), device=x1.device, dtype=x1.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_relu_kernel[(B,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
