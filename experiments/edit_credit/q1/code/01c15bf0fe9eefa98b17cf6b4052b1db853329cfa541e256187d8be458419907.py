import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(x_ptr, indices_ptr, src_ptr, out_ptr,
                             batch_size, input_size, num_classes,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # compute softplus for this row across input_size columns
    base = row * input_size
    # scatter positions for this row
    # We'll compute softplus into out, then apply scatter.
    # First write softplus values.
    for start in tl.range(0, input_size, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < input_size
        val = tl.load(x_ptr + base + offs, mask=mask)
        sp = tl.math.softplus(val)
        tl.store(out_ptr + base + offs, sp, mask=mask)

    # apply scatter: out[row, indices[row,c]] = src[row,c]
    for c in range(num_classes):
        idx = tl.load(indices_ptr + row * num_classes + c)
        src_val = tl.load(src_ptr + row * num_classes + c)
        tl.store(out_ptr + base + idx, src_val)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        batch_size = x.shape[0]
        out = torch.empty_like(x)
        _softplus_scatter_kernel[(batch_size,)](
            x, indices, src, out,
            batch_size, self.input_size, self.num_classes,
            BLOCK_SIZE=1024,
        )
        return out
