import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_mul_kernel(
    x_ptr, out_ptr, p1_ptr, p2_ptr,
    factor, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    p1 = tl.load(p1_ptr)
    p2 = tl.load(p2_ptr)
    out = x * factor * p1 + p2
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        factor = self.factor
        if isinstance(factor, torch.Tensor):
            factor = factor.item()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _affine_mul_kernel[grid](
            x, out,
            self.param_dict["param1"], self.param_dict["param2"],
            factor, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
