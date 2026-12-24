import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # X is [B, 1, H, W]; each program handles one (batch, height) row of length W
    h = W // BLOCK_SIZE  # number of blocks per row (W % BLOCK_SIZE == 0)
    b = pid // (H * h)
    r = pid % (H * h)
    hh = r // h
    cb = r % h
    offs = cb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    ptr = X + ((b * H + hh) * W) + offs
    x = tl.load(ptr).to(tl.float32)
    s = tl.sigmoid(x)
    m = x * s
    prod = tl.prod(m)
    optr = OUT + (b * H + hh)
    tl.store(optr, prod.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x2 = x.contiguous()
        out = torch.empty((B, C, H), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(W)
        h = W // BLOCK_SIZE
        grid = (B * C * H * h,)
        _mish_prod_kernel[grid](x2, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
