import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_add_kernel(x_ptr, p1_ptr, p2_ptr, out_ptr, factor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    p1 = tl.load(p1_ptr)
    p2 = tl.load(p2_ptr)
    y = x * factor * p1 + p2
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_add_kernel[grid](
            x, self.param_dict["param1"], self.param_dict["param2"], out,
            self.factor, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
