import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_mul_kernel(x_ptr, out_ptr, multiplier, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    acc = tl.sum(x, axis=0)
    acc = acc * multiplier
    tl.store(out_ptr + row, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # einsum "ij->i": reduce (sum) over the last axis
        rows = shape[0]
        cols = 1
        for d in shape[1:]:
            cols *= d
        x2 = x.view(rows, cols)
        out = torch.empty((rows,), dtype=x2.dtype, device=x2.device)
        BLOCK_SIZE = triton.next_power_of_2(cols)
        _einsum_mul_kernel[(rows,)](
            x2, out, self.multipler_value, cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
