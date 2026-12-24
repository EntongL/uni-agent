import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, w_ptr, out_ptr,
                       C, HW,
                       eps,
                       BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    c0 = tl.program_id(1)
    c = c0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_c = c < C
    w = tl.load(w_ptr + 0)
    hw = tl.arange(0, HW)

    sumsq = tl.zeros((HW,), dtype=x_ptr.dtype.element_ty)
    for ci in tl.static_range(BLOCK_SIZE):
        cidx = c0 * BLOCK_SIZE + ci
        if cidx < C:
            base = x_ptr + ((r * C + cidx) * HW) + hw
            xv = tl.load(base)
            relu = tl.maximum(xv, 0.0)
            yv = relu + w * (xv - relu)
            tl.store(out_ptr + ((r * C + cidx) * HW) + hw, yv)
            sumsq += yv * yv

    denom = tl.sqrt(sumsq + eps)
    for ci in tl.static_range(BLOCK_SIZE):
        cidx = c0 * BLOCK_SIZE + ci
        if cidx < C:
            base = out_ptr + ((r * C + cidx) * HW) + hw
            yv = tl.load(base)
            tl.store(base, yv / denom)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init

    def forward(self, x):
        num_parameters = x.shape[1]
        weight = torch.full((num_parameters,), self.init, dtype=x.dtype, device=x.device)
        x = x.contiguous()
        R, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        eps = 1e-12
        if x.dtype == torch.float32:
            eps = 1e-12
        elif x.dtype == torch.float16:
            eps = 1e-6
        else:
            eps = 1e-12

        BLOCK_SIZE = triton.next_power_of_2(C)
        _prelu_norm_kernel[(R, 1)](x, weight, out, C, HW, eps,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
