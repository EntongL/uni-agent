import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(
    x_ptr, w_ptr, out_ptr,
    HW, C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    b = tl.program_id(1)

    offs = t * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    x_base = x_ptr + b * C * HW
    out_base = out_ptr + b * HW

    acc = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    for c in tl.static_range(C):
        x = tl.load(x_base + c * HW + offs, mask=m, other=float("-inf")).to(tl.float32)
        wc = tl.load(w_ptr + c)
        p = tl.where(x > 0, x, wc * x)
        acc = tl.maximum(acc, p)

    tl.store(out_base + offs, acc.to(out_base.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)

        max_ntile = 65535 // B
        nt_needed = (HW + 1023) // 1024
        NTILE = nt_needed if nt_needed <= max_ntile else max_ntile
        BLOCK = (HW + NTILE - 1) // NTILE

        _prelu_max_kernel[(NTILE, B)](
            x, self.prelu.weight, out,
            HW, C,
            BLOCK=BLOCK,
        )
        return out
