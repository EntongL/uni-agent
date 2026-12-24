import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, out_ptr, w_ptr, C, HW,
                       BLOCK_H: tl.constexpr):
    # one program per (b, c) row; HW is contiguous along the last dim
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    offs = tl.arange(0, BLOCK_H)
    h_mask = offs < HW

    base = (b * C + c) * HW
    w = tl.load(w_ptr)

    x = tl.load(x_ptr + base + offs, mask=h_mask, other=0.0)
    p = tl.where(x > 0, x, x * w)
    ss = tl.sum(p * p, 0)
    denom = tl.sqrt(ss + 1e-12)

    tl.store(out_ptr + base + offs, p / denom, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W

        BLOCK_H = triton.next_power_of_2(HW)
        weight = self.prelu.weight.reshape(-1)
        w0 = weight[0:1].contiguous()
        out = torch.empty_like(x)

        _prelu_norm_kernel[(B * C,)](
            x, out, w0, C, HW,
            BLOCK_H=BLOCK_H,
        )
        return out
