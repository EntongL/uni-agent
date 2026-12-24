import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, batch_size, size):
    # Each program handles one batch element's size x size matrix
    b = tl.program_id(0)
    # Load the full size x size tile
    rows = tl.arange(0, size)
    cols = tl.arange(0, size)
    x = tl.load(x_ptr + b * size * size + rows[:, None] * size + cols[None, :])
    # Apply tril (keep lower triangle including diagonal)
    mask = rows[:, None] >= cols[None, :]
    x = tl.where(mask, x, 0.0)
    # Apply sign
    result = tl.sign(x)
    tl.store(out_ptr + b * size * size + rows[:, None] * size + cols[None, :], result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        size = x.shape[1]
        _tril_sign_kernel[(batch_size,)](x, out, batch_size, size)
        return out
