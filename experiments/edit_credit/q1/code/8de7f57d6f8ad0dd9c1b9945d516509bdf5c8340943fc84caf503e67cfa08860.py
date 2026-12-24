import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                                   in_size, out_size,
                                   IN_BLOCK: tl.constexpr, OUT_BLOCK: tl.constexpr):
    # each program handles one in_index
    i = tl.program_id(0)
    if i >= in_size:
        return
    x_val = tl.load(x_ptr + i)
    out_idx = tl.arange(0, OUT_BLOCK)
    mask = out_idx < out_size
    y_val = tl.load(y_ptr + out_idx, mask=mask, other=0.0)
    # z1 = x (broadcast over out), z2 = y
    # stack along last dim -> pairs (z1, z2), view(-1, 2)
    # output row = i * out_size + out_idx, col 0 = sigmoid(x), col 1 = sigmoid(y)
    sx = tl.sigmoid(x_val)
    sy = tl.sigmoid(y_val)
    base = i * out_size
    tl.store(out_ptr + (base + out_idx) * 2 + 0, sx, mask=mask)
    tl.store(out_ptr + (base + out_idx) * 2 + 1, sy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        out = torch.empty((self.in_size * self.out_size, 2),
                          device=x.device, dtype=x.dtype)
        in_size = x.size(0)
        out_size = y.size(0)
        IN_BLOCK = max(16, triton.next_power_of_2(in_size))
        OUT_BLOCK = max(16, triton.next_power_of_2(out_size))
        grid = (in_size,)
        _meshgrid_stack_sigmoid_kernel[grid](
            x, y, out, in_size, out_size,
            IN_BLOCK=IN_BLOCK, OUT_BLOCK=OUT_BLOCK,
        )
        return out
