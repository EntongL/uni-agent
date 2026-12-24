import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_affine_kernel(
    X,
    p1,
    p2,
    OUT,
    factor,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    c1 = tl.load(p1)
    c2 = tl.load(p2)
    y = x * factor * c1 + c2
    tl.store(OUT + offs, y, mask=mask)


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
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mul_affine_kernel[grid](
            x,
            self.param_dict["param1"],
            self.param_dict["param2"],
            out,
            self.factor,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
