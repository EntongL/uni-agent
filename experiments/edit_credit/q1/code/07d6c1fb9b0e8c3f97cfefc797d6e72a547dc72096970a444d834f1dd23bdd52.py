import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr, input_size,
                          batch_size: tl.constexpr):
    row = tl.program_id(0)
    # gather indices for this row: index[row, :] shape (5,)
    cols = tl.arange(0, 8)
    mask = cols < 5
    idx = tl.load(index_ptr + row * 5 + cols, mask=mask, other=0)
    # load x[row, idx]
    vals = tl.load(x_ptr + row * input_size + idx, mask=mask, other=0.0)
    # torch.round: round half to even
    floored = tl.floor(vals)
    frac = vals - floored
    rounded = tl.where(frac > 0.5, floored + 1,
                       tl.where(frac < 0.5, floored,
                                tl.where(floored % 2 == 0, floored, floored + 1)))
    tl.store(out_ptr + row * 5 + cols, rounded, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        out = torch.empty((self.index_size[0], self.index_size[1]),
                          device=x.device, dtype=x.dtype)
        batch_size = self.index_size[0]
        _round_gather_kernel[(batch_size,)](
            x, index, out, self.input_size,
            batch_size=batch_size,
        )
        return out
