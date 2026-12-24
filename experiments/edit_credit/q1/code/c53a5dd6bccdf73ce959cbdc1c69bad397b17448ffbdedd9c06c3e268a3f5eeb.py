import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(x_ptr, out_ptr, N_COLS: tl.constexpr):
    row = tl.program_id(0)
    # Load the row of size N_COLS
    cols = tl.arange(0, N_COLS)
    x = tl.load(x_ptr + row * N_COLS + cols)
    # Softmax along dim 1
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    softmax_x = exp_x / tl.sum(exp_x, axis=0)
    # logical_or(softmax[0] > 0.5, softmax[1] > 0.5)
    result = (softmax_x[0] > 0.5) | (softmax_x[1] > 0.5)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.bool)
        _softmax_logical_or_kernel[(x.shape[0],)](x, out, N_COLS=x.shape[1])
        return out
