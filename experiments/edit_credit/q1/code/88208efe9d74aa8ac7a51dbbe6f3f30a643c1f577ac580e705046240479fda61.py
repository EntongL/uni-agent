import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, W, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * W
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x * tl.sigmoid(x)
    x = tl.where(mask, x, 1.0)
    cp = tl.cumprod(x, 0)
    acc = tl.sum(tl.where(offs == W - 1, cp, 0.0), 0)
    tl.store(out_ptr + pid, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        W = shape[-1]
        N = x.numel() // W
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(W)
        _mish_prod_kernel[(N,)](x, out, W, BLOCK_W=BLOCK_W)
        return out.reshape(shape[:-1])
