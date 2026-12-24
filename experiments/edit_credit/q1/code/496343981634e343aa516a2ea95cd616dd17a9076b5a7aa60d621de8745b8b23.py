import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    x_ptr, out_ptr,
    batch, height, width,
    input_dim,
    BLOCK: tl.constexpr,
):
    # x: (batch, height, width)
    # out: (input_dim, input_dim, batch, height, width)
    # out[a, b, i, j, k] = hardswish(x[i, j, k])
    # flat index in x: ((i * height) + j) * width + k
    pid = tl.program_id(0)
    total = batch * height * width
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        hs = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
        # write to all input_dim*input_dim planes at same (i,j,k)
        for plane in range(input_dim * input_dim):
            tl.store(out_ptr + plane * total + idx, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, height, width = x.shape
        out = torch.empty(
            (self.input_dim, self.input_dim, batch, height, width),
            dtype=x.dtype, device=x.device,
        )
        grid = (256,)
        _hardswish_stack_kernel[grid](
            x, out,
            batch, height, width,
            self.input_dim,
            BLOCK=1024,
        )
        return out
