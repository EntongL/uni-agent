import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr,
                      B, C, H, W):
    b = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)

    # product of mish(x[b, c, h, w]) over h = 0..H-1
    base = ((b * C + c) * H + 0) * W + w
    prod = 1.0
    for h in tl.range(0, H):
        x = tl.load(x_ptr + base + h * W).to(tl.float32)
        # mish(x) = x * tanh(softplus(x)) = x * exp(x) / (1 + exp(x))
        ex = tl.exp(x)
        y = x * ex / (1.0 + ex)
        prod = prod * y

    out_off = ((b * C + c) * H + 0) * W + w
    tl.store(out_ptr + out_off, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, W), dtype=x.dtype, device=x.device)
        _mish_prod_kernel[(B, C, W)](x, out, B, C, H, W)
        return out
