import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, OUT, divisor, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # sigmoid(x) = 1 / (1 + exp(-x))
    neg_exp = tl.exp(-x)
    sig = 1.0 / (1.0 + neg_exp)
    result = sig / divisor
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor: float):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        # number of programs needed to cover all elements
        num_programs = triton.cdiv(total_elements, BLOCK_SIZE)
        _sigmoid_div_kernel[(num_programs,)](
            x, out, self.divisor, total_elements, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
