import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_static(
    x_ptr, w_ptr, out_ptr,
    B, C, HW,
    C_STATIC: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // HW
    hwp = pid % HW

    out_base = out_ptr + b * HW + hwp
    acc = tl.full((), float("-inf"), dtype=tl.float32)

    for c in tl.static_range(C_STATIC):
        x_off = b * C * HW + c * HW + hwp
        x = tl.load(x_ptr + x_off).to(tl.float32)
        wc = tl.load(w_ptr + c)
        pos = x > 0
        p = tl.where(pos, x, wc * x)
        acc = tl.maximum(acc, p)

    tl.store(out_base, acc)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        _prelu_max_static[(B * HW,)](
            x, self.prelu.weight, out,
            B, C, HW,
            C_STATIC=C,
        )
        return out
