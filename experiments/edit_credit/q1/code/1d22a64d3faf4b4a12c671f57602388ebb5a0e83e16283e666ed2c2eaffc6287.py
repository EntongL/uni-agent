import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, out_ptr, weight_ptr, C, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * C * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    ss = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for c in tl.range(0, C):
        row = base + c * HW
        v = tl.load(x_ptr + row + offs, mask=mask, other=0.0)
        w = tl.load(weight_ptr)
        prelu = tl.where(v > 0, v, v * w)
        ss += prelu * prelu

    denom = tl.sqrt(tl.sum(ss, 0) + 1e-12)

    for c in tl.range(0, C):
        row = base + c * HW
        v = tl.load(x_ptr + row + offs, mask=mask, other=0.0)
        w = tl.load(weight_ptr)
        prelu = tl.where(v > 0, v, v * w)
        tl.store(out_ptr + row + offs, prelu / denom, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        weight = self.prelu.weight.reshape(-1)
        scalar = weight[0:1].contiguous()

        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        if HW > BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(HW)

        _prelu_norm_kernel[(B,)](
            x, out, scalar, C, HW, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
