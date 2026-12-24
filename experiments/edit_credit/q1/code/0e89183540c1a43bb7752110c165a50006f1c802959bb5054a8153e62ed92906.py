import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, R, m,
                                  ROW_STRIDE_X, COL_STRIDE_X,
                                  ROW_STRIDE_O, COL_STRIDE_O,
                                  BLOCK_N: tl.constexpr):
    row = tl.program_id(1)
    src_row = row // R
    x_base = x_ptr + src_row * ROW_STRIDE_X
    out_base = out_ptr + row * ROW_STRIDE_O
    col_start = tl.program_id(0) * BLOCK_N
    for off in tl.range(col_start, m, BLOCK_N * tl.num_programs(0)):
        ccols = off + tl.arange(0, BLOCK_N)
        cmask = ccols < m
        v = tl.load(x_base + ccols * COL_STRIDE_X, mask=cmask)
        sn = tl.sin(v)
        cs = tl.cos(v)
        tanv = sn / cs
        tl.store(out_base + ccols * COL_STRIDE_O, tanv, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        x = x.contiguous()
        shape = list(x.shape)
        if self.repeat_interleave_dim == 0:
            n = shape[0]
            m = 1
            for s in shape[1:]:
                m *= s
            n_out = n * R
            x2 = x.reshape(n, m)
            out2 = torch.empty((n_out, m), dtype=x.dtype, device=x.device)
            BLOCK_N = min(1024, max(1, triton.next_power_of_2(m)))
            _repeat_interleave_tan_kernel[(triton.cdiv(m, BLOCK_N), n_out)](
                x2, out2, R, m,
                x2.stride(0), x2.stride(1),
                out2.stride(0), out2.stride(1),
                BLOCK_N,
            )
            return out2.reshape((n_out,) + tuple(shape[1:]))
        else:
            # general dim (dim != 0): reference-equivalent op
            xr = torch.repeat_interleave(x, R, self.repeat_interleave_dim)
            return torch.tan(xr)
