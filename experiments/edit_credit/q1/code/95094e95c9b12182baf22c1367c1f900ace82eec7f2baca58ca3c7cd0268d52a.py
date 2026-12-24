import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    x_ptr, out_ptr,
    n_out,
    input_dim1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(x_ptr + input_dim1 + offs, mask=mask)

    # Reference logical_or on non-bool (float) operands yields a bool tensor:
    # True where (a != 0) | (b != 0).  Emit as int1 (bool) to match dtype.
    res = ((a != 0) | (b != 0)).to(tl.int1)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        B = x.shape[0]
        n_out = self.input_dim2 - self.input_dim1
        out = torch.empty((B, n_out), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 64
        n_blocks = (n_out + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (B * n_blocks,)
        _flatten_logical_or_kernel[grid](
            x, out, n_out,
            self.input_dim1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
