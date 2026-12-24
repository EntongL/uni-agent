import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_prelu_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.ceil(x)
    # PReLU: weight * x if x < 0 else x
    w = tl.load(weight_ptr + (offs % tl.num_programs(0)), mask=mask)
    out = tl.where(x < 0, w * x, x)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, prelu_num_parameters: int):
        super().__init__()
        self.prelu = nn.PReLU(prelu_num_parameters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _ceil_prelu_kernel[grid](
            x, self.prelu.weight, out, n_elements, BLOCK=BLOCK
        )
        return out
