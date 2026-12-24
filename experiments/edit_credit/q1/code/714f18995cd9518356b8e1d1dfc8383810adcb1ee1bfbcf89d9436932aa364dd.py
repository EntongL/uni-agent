import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    M,                  # elements per row = prod of all dims after dim 0 (contiguous)
    R: tl.constexpr,    # repeat_times (each input row repeated R times along dim 0)
    BLOCK: tl.constexpr,
):
    # torch.repeat_interleave(x, R, dim=0) on a row-major contiguous tensor:
    #   output row o (0 <= o < N*R)  <-  input row (o // R)
    # Each program copies one *contiguous* input row into R consecutive output
    # rows.  A row holds M consecutive elements, so a single 2-D masked load of
    # [R, BLOCK] gathers the whole source row (R copies) and one masked store
    # writes the R destination rows.  Values are copied bit-exactly in the
    # original dtype (no arithmetic), reproducing the clone+repeat exactly.
    i = tl.program_id(0)            # input row index
    b = tl.arange(0, BLOCK)
    rm = tl.arange(0, R)
    col = b % M
    rsel = b // M                   # which of the R destination rows this element goes to

    x2d = tl.load(x_ptr + i * M + col[None, :], mask=(col[None, :] < M), other=0.0)

    dst = (i * R + rm[:, None]) * M + col[None, :]
    m2d = (rm[:, None] < R) & (col[None, :] < M)
    tl.store(out_ptr + dst, x2d[None, :], mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = int(self.repeat_times)
        x = x.contiguous()
        N = x.shape[0]
        M = x.numel() // N          # prod of all dims after dim 0
        out = torch.empty((N * R, *x.shape[1:]), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _clone_repeat_interleave_kernel[(N,)](x, out, M, R=R, BLOCK=BLOCK)
        return out
