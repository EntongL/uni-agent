import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    a = tl.load(X1 + row * K + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(X2 + row * K + offs, mask=mask, other=1.0).to(tl.float32)
    # Product over the row computed in fp32 by a sequential accumulation.
    # fp32 keeps |d| in range (no fp16 under/overflow) and never hits a
    # fp32-only libm path, unlike log/exp of a fp16 tile.
    acc = 1.0
    for i in tl.static_range(BLOCK_SIZE):
        if i < K:
            acc = acc * (a[offs[i]] - b[offs[i]])
    tl.store(OUT + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        # torch.prod keeps the input dtype; mirror that for the out buffer.
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _rowprod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
