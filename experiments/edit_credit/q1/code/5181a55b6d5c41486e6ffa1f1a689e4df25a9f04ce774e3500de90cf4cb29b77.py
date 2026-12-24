import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_add_kernel(x_ptr, p1_ptr, p2_ptr, out_ptr, N, factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    p1 = tl.load(p1_ptr)
    p2 = tl.load(p2_ptr)
    vals = tl.load(x_ptr + offs, mask=mask)
    res = vals * factor * p1 + p2
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        factor = self.factor
        if isinstance(factor, torch.Tensor):
            factor_val = float(factor.reshape(-1)[0].item())
        else:
            factor_val = float(factor)

        p1 = self.param_dict["param1"].reshape(1)
        p2 = self.param_dict["param2"].reshape(1)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_add_kernel[grid](x, p1, p2, out, N, factor_val, BLOCK_SIZE=BLOCK_SIZE)
        return out
