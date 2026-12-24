import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_add_kernel(x_ptr, out_ptr, p1_ptr, p2_ptr, factor, n,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    p1 = tl.load(p1_ptr)
    p2 = tl.load(p2_ptr)
    r = x * factor * p1 + p2
    tl.store(out_ptr + offs, r, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        BLOCK_SIZE = _next_pow2(max(n, 1))
        out = torch.empty_like(x)
        p1 = self.param_dict["param1"].reshape(1)
        p2 = self.param_dict["param2"].reshape(1)
        f = float(self.factor)
        _mul_add_kernel[(1,)](x, out, p1, p2, f, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
