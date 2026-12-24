import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                        N,  # rows (M)
                        D,  # feature dim (dim=1)
                        BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x1 = tl.load(x1_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)

    num = tl.sum(x1 * x2)
    den1 = tl.sqrt(tl.sum(x1 * x1))
    den2 = tl.sqrt(tl.sum(x2 * x2))

    sim = num / (den1 * den2)
    relu = tl.maximum(sim, 0.0)

    tl.store(out_ptr + row, relu)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, D = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)

        BLOCK_D = triton.next_power_of_2(D)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, D, BLOCK_D=BLOCK_D)
        return out
