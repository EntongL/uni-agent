import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_prelu_normalize_kernel(x_ptr, w_ptr, out_ptr,
                                  HW, C, total,
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // C
    c = pid % C
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    base = x_ptr + row * (C * HW) + c * HW
    x = tl.load(base + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + c)
    y = tl.where(x > 0, x, x * w)
    ss = tl.sum(tl.where(mask, y * y, 0.0))
    denom = tl.sqrt(ss + 1e-12)
    y = y / denom
    tl.store(out_ptr + row * (C * HW) + c * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), float(init), dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        total = C * HW
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _fused_prelu_normalize_kernel[grid](x, self.weight, out,
                                            HW, C, total,
                                            BLOCK_SIZE=BLOCK_SIZE)
        return out
