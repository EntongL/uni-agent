import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_add_kernel(x_ptr, out_ptr, p0_ptr, p1_ptr, N, COL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    col = offs % COL
    p0 = tl.load(p0_ptr + col, mask=mask)
    p1 = tl.load(p1_ptr + col, mask=mask)
    tl.store(out_ptr + offs, s + p0 + p1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_list):
        super().__init__()
        self.param_list = nn.ParameterList(param_list)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        COL = self.param_list[0].numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _sign_add_kernel[grid](
            x, out, self.param_list[0], self.param_list[1], N, COL, BLOCK=BLOCK,
        )
        return out
