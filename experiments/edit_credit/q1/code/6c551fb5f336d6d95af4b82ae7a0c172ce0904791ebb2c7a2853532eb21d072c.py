import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x1 = tl.load(x1_ptr + pid * N + offs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptr + pid * N + offs, mask=mask, other=0.0)

    dot = tl.sum(x1 * x2, axis=0)
    norm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    norm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))

    denom = norm1 * norm2
    denom = tl.where(denom > 0, denom, 1.0)
    sim = dot / denom
    sim = tl.maximum(sim, 0.0)

    tl.store(out_ptr + pid, sim)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty(M, device=x1.device, dtype=x1.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
