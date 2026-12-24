import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, R, before, after,
                                  ridx, cidx,
                                  BLOCK_N: tl.constexpr):
    row_out = tl.program_id(0)
    before_idx = tl.program_id(1)
    src_row = row_out // R
    src_flat = (before_idx * ridx + src_row) * cidx
    dst_flat = (before_idx * ridx + row_out) * cidx
    ccols = tl.arange(0, BLOCK_N)
    cmask = ccols < after
    v = tl.load(x_ptr + src_flat + ccols, mask=cmask)
    sn = tl.sin(v)
    cs = tl.cos(v)
    tanv = sn / cs
    tl.store(out_ptr + dst_flat + ccols, tanv, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        dim = self.repeat_interleave_dim
        if dim < 0:
            dim += ndim
        n = shape[dim]
        n_out = n * R
        before = 1
        after = 1
        for i in range(0, dim):
            before *= shape[i]
        for i in range(dim + 1, ndim):
            after *= shape[i]
        x2 = x.reshape(before, n, after)
        out2 = torch.empty((before, n_out, after), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(after)
        if BLOCK_N > 1024:
            BLOCK_N = 1024
        ridx = n * after
        cidx = after
        _repeat_interleave_tan_kernel[(n_out, before)](
            x2, out2, R, before, after, ridx, cidx,
            BLOCK_N,
        )
        return out2.reshape((before, n_out, after))
