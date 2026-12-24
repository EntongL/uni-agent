import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, in_size, out_size,
                                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # x index for this row
    x_val = tl.load(x_ptr + row)
    # y indices for this row's out_size columns
    y_offs = tl.arange(0, BLOCK)
    y_mask = y_offs < out_size
    y_vals = tl.load(y_ptr + y_offs, mask=y_mask, other=0.0)
    # z1 = x_val (broadcast over columns), z2 = y_vals
    z1 = tl.full([BLOCK], x_val, dtype=x_val.dtype)
    z2 = y_vals
    # stack along last dim -> interleave (z1, z2) per column
    # output layout: row-major over (in_size, out_size, 2) flattened to (-1, 2)
    # out[row * out_size * 2 + col * 2 + 0] = sigmoid(z1)
    # out[row * out_size * 2 + col * 2 + 1] = sigmoid(z2)
    s1 = tl.sigmoid(z1)
    s2 = tl.sigmoid(z2)
    base = row * out_size * 2
    tl.store(out_ptr + base + y_offs * 2 + 0, s1, mask=y_mask)
    tl.store(out_ptr + base + y_offs * 2 + 1, s2, mask=y_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        out = torch.empty((self.in_size * self.out_size, 2),
                          device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(self.out_size)
        grid = (self.in_size,)
        _meshgrid_stack_sigmoid_kernel[grid](
            x, y, out, self.in_size, self.out_size, BLOCK=BLOCK,
        )
        return out
