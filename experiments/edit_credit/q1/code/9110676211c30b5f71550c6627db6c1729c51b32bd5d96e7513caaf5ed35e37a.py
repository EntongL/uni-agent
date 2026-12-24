import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_flat_kernel(X, OUT, H, NELEM, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NELEM

    a = tl.load(X + offs, mask=mask, other=0.0)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    tl.store(OUT + offs, a, mask=mask)


@triton.jit
def _glu_gate_kernel(X, A, OUT, H, NELEM, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NELEM

    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(X + offs, mask=mask, other=0.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    sig = 1.0 / (1.0 + tl.exp(-b))
    out = a * sig

    out_ptr = OUT + offs // H * H + (offs % H)
    tl.store(out_ptr, out, mask=mask)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[-1] // 2
        NELEM = x.numel() // 2
        M = NELEM // H
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)
        a = torch.empty((NELEM,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        _relu6_glu_flat_kernel[_cdiv(NELEM, BLOCK_SIZE)](
            x, a, H, NELEM, BLOCK_SIZE=BLOCK_SIZE
        )
        _glu_gate_kernel[_cdiv(NELEM, BLOCK_SIZE)](
            x, a, out, H, NELEM, BLOCK_SIZE=BLOCK_SIZE
        )

        return out.reshape(x.shape[:-1] + (H,))
