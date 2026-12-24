import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr,
                      B, H, W,
                      BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)

    base = ((b * H + c) * W + w)
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W

    # gather one element per row along dim 2 (H)
    x = tl.load(x_ptr + base + offs * W, mask=mask, other=1.0)
    x = x.to(tl.float32)

    # mish(x) = x * tanh(softplus(x)), softplus(x) = log(1 + exp(x))
    z = tl.log(1.0 + tl.exp(x))
    # tanh(z) = 1 - 2 / (exp(2z) + 1)
    ez = tl.exp(2.0 * z)
    tanh_z = 1.0 - 2.0 / (ez + 1.0)
    y = x * tanh_z

    prod = tl.prod(y, axis=0)
    out_off = ((b * H + c) * W + w)
    tl.store(out_ptr + out_off, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, W), dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(W)
        _mish_prod_kernel[(B, C, W)](x, out, B, H, W, BLOCK_W=BLOCK_W)
        return out
