import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _premul_kernel(x_ptr, alpha_ptr, scale_ptr, out_ptr, n_elements, plane, num_ch, BLOCK: tl.constexpr):
    s = tl.load(scale_ptr)
    num_progs = tl.num_programs(0)
    for tile in range(0, tl.cdiv(n_elements, BLOCK), num_progs):
        offs = (tile * BLOCK + tl.program_id(0) * BLOCK) + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        ch = (offs // plane) % num_ch
        a = tl.load(alpha_ptr + ch, mask=mask)
        y = tl.where(x > 0, x, a * x) * s
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters: int, init_value: float = 0.25, alpha_shape: tuple = (1,)):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.alpha = nn.Parameter(torch.full(alpha_shape, init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        plane = x.shape[2] * x.shape[3]
        num_ch = x.shape[1]
        BLOCK = 1024
        grid = (256,)
        _premul_kernel[grid](
            x, self.prelu.weight, self.alpha, out, n_elements, plane, num_ch, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
