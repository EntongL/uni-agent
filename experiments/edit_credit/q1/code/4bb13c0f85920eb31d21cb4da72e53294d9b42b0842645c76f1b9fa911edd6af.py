import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_kernel(x_ptr, out_ptr, N, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # sum over dim of (tanh(x) != 0)
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        if dim == 0:
            # x is [M, N], row indexes N dim; sum over M (dim 0)
            vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        else:
            # sum over N (dim 1), row indexes M dim
            vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        t = tl.math.tanh(vals)
        total += tl.sum(tl.where(t != 0, 1, 0).to(tl.int32))
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # count_nonzero over dim=self.input_size
        dim = self.input_size
        # result shape: remove dim
        if dim == 0:
            out_shape = shape[1:]
            N = shape[0]  # size along dim being reduced
            rows = shape[1] if len(shape) > 1 else 1
        else:
            out_shape = shape[:-1]
            N = shape[-1]
            rows = shape[0]
        out = torch.empty(out_shape, dtype=torch.int32, device=x.device)
        BLOCK = 128
        grid = (rows,)
        _tanh_count_nonzero_kernel[grid](x, out, N, dim, BLOCK=BLOCK)
        return out
