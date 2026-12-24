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
    neg_x = -x
    exp_neg_x = tl.exp(neg_x)
    sigmoid_x = 1.0 / (1.0 + exp_neg_x)
    result = sigmoid_x / divisor
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor: float):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _sigmoid_div_kernel[grid](x, out, self.divisor, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
