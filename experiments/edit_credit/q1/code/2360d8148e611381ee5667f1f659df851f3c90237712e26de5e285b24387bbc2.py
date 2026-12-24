import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_mul_kernel(x_ptr, out_ptr, scale, bias, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    out = x * scale + bias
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
        out = torch.empty_like(x)
        n = x.numel()
        x_f = x.view(-1)
        out_f = out.view(-1)

        p1 = self.param_dict["param1"]
        p2 = self.param_dict["param2"]

        scale = (self.factor * p1).item()
        bias = p2.item()

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _affine_mul_kernel[grid](
            x_f, out_f,
            scale, bias,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    return [torch.randn(1000)]


def get_init_inputs():
    return [0.5]
