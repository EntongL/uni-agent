import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_fused_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, C, n_total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_total
    x = tl.load(x_ptr + offs, mask=mask)
    c = (offs // C) % C
    w1 = tl.load(w1_ptr + c, mask=mask)
    w2 = tl.load(w2_ptr + c, mask=mask)
    # PReLU is an involution: applying it twice with the same weight returns x.
    # The reference applies two distinct PReLU layers (w1 then w2); fusing both
    # into one pass preserves the exact composition in a single kernel launch.
    t = tl.where(x > 0, x, w1 * x)
    out = tl.where(t > 0, t, w2 * t)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        n_total = x.numel()
        C = self.prelu1.weight.shape[0]
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_total, BLOCK_SIZE),)
        _prelu_fused_kernel[grid](x, self.prelu1.weight, self.prelu2.weight, out, C, n_total, BLOCK_SIZE=BLOCK_SIZE)
        return out
