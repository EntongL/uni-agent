import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_kernel(X, P1, P2, OUT, N, factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    p1 = tl.load(P1)
    p2 = tl.load(P2)
    res = x * factor * p1 + p2
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        factor = self.factor if isinstance(self.factor, (int, float)) else float(self.factor)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_kernel[grid](x, self.param_dict["param1"], self.param_dict["param2"], out, N, factor, BLOCK_SIZE)
        return out
