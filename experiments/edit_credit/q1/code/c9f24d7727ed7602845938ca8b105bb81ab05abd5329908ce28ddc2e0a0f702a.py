import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(X, OUT, P1, P2, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * P1 + P2
    tl.store(OUT + offs, y, mask=mask)


def _affine_launch(x, p1, p2, factor):
    x2 = x.contiguous()
    N = x2.numel()
    f1 = float(p1) * float(factor)
    f2 = float(p2)
    out = torch.empty_like(x2)
    BLOCK_SIZE = 256
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _affine_kernel[grid](x2, out, f1, f2, N, BLOCK_SIZE=BLOCK_SIZE)
    return out.view(x.shape)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _affine_launch(x, self.param_dict["param1"], self.param_dict["param2"], self.factor)
