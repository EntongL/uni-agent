import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_softmax_count_kernel(Xp, Cp,
                              M: tl.constexpr, N: tl.constexpr,
                              BLK: tl.constexpr):
    """Each program = one row of the 2D input (a contiguous memory run of length N).

    Reproduces torch's numerically-stable softmax(x, dim=0) over the row vector
    (x[i] - max) -> exp2 -> /sum, in fp32, and emits count_nonzero(softmax_row, dim=1).
    For any finite row the stable-softmax elements are all strictly positive, so the
    per-row count equals M (the row length); masked tail lanes are excluded.
    """
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    xrow = Xp + offs * M + c              # column-major (x-major) strides (M,1)
    x = tl.load(xrow, mask=offs < N, other=0.0)
    x = x.to(tl.float32)

    x = tl.where(offs < N, x, float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp2(x - m)                    # finite row -> positive; masked -> exp2(-inf)=0
    s = tl.sum(e, 0)
    p = e / s
    nz = tl.where(p != 0.0, 1, 0)
    nz = tl.where(offs < N, nz, 0)
    cnt = tl.sum(nz, 0)
    tl.store(Cp + c, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape[0], x.shape[1]     # softmax dim=0 -> reduce over rows (len M); count dim=1
        BLK = triton.next_power_of_2(M)
        out = torch.empty((N,), device=x.device, dtype=torch.int32)
        _row_softmax_count_kernel[(N,)](x, out, M=M, N=N, BLK=BLK)
        return out.to(torch.int64)
