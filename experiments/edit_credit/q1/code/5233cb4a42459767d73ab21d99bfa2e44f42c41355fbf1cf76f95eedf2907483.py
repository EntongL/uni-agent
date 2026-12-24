import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(X1 + row * K + offs).to(tl.float32)
    b = tl.load(X2 + row * K + offs).to(tl.float32)
    # Elementwise product over the row, computed in fp32 so |d| stays in range
    # and the reduction mirrors torch.prod (fp32 golden) without touching the
    # fp32-only log/exp libm paths or the broken tl.maximum reduce in this build.
    val = tl.prod(a - b, 0)
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _rowprod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
