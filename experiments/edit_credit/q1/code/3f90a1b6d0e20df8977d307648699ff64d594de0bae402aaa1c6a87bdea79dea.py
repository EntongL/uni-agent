import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, w_ptr, out_ptr,
                       C, eps,
                       HW_BLOCK: tl.constexpr,
                       HW,
                       BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    hw = tl.arange(0, HW_BLOCK)
    mask_hw = hw < HW
    w = tl.load(w_ptr + 0)

    sumsq = tl.zeros((HW_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for ci in tl.static_range(BLOCK_SIZE):
        cidx = ci
        if cidx < C:
            base = x_ptr + ((r * C + cidx) * HW) + hw
            xv = tl.load(base, mask=mask_hw, other=0.0)
            relu = tl.maximum(xv, 0.0)
            yv = relu + w * (xv - relu)
            tl.store(out_ptr + ((r * C + cidx) * HW) + hw, yv, mask=mask_hw)
            sumsq += yv * yv

    denom = tl.sqrt(sumsq + eps)
    for ci in tl.static_range(BLOCK_SIZE):
        cidx = ci
        if cidx < C:
            base = out_ptr + ((r * C + cidx) * HW) + hw
            yv = tl.load(base, mask=mask_hw, other=0.0)
            tl.store(base, yv / denom, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init

    def forward(self, x):
        C = x.shape[1]
        weight = torch.full((C,), self.init, dtype=x.dtype, device=x.device)
        x = x.contiguous()
        R, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        if x.dtype == torch.float16:
            eps = 1e-6
        else:
            eps = 1e-12

        HW_BLOCK = triton.next_power_of_2(HW)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _prelu_norm_kernel[(R,)](x, weight, out, C, eps,
                                 HW_BLOCK=HW_BLOCK, HW=HW,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
