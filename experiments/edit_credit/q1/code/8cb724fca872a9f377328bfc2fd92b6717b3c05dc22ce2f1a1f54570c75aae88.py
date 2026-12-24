import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(X, Out, P1, P2, scale, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    p1 = tl.load(P1)
    p2 = tl.load(P2)
    y = x * (scale * p1) + p2
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        scale = self.factor if isinstance(self.factor, float) else float(self.factor)
        _affine_kernel[grid](
            x, out,
            self.param_dict["param1"], self.param_dict["param2"],
            scale, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
