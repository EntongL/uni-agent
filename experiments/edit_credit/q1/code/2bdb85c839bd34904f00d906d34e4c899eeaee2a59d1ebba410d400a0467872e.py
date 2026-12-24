import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(x_ptr, out_ptr):
    row = tl.program_id(0)
    # Load the 3 elements of the row
    x0 = tl.load(x_ptr + row * 3 + 0)
    x1 = tl.load(x_ptr + row * 3 + 1)
    x2 = tl.load(x_ptr + row * 3 + 2)
    # Softmax along dim 1 (3 elements)
    x_max = tl.maximum(tl.maximum(x0, x1), x2)
    e0 = tl.exp(x0 - x_max)
    e1 = tl.exp(x1 - x_max)
    e2 = tl.exp(x2 - x_max)
    total = e0 + e1 + e2
    s0 = e0 / total
    s1 = e1 / total
    # logical_or(s0 > 0.5, s1 > 0.5)
    result = (s0 > 0.5) | (s1 > 0.5)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.bool)
        _softmax_logical_or_kernel[(x.shape[0],)](x, out)
        return out
