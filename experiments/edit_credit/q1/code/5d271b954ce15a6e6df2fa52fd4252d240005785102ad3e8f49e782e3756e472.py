import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(x_ptr, y_ptr, out_ptr, M, N, ROWS_PER_PROG,
                    BN: tl.constexpr):
    pid = tl.program_id(0)
    rbase = pid * ROWS_PER_PROG
    m0 = rbase
    m1 = rbase + ROWS_PER_PROG
    rn = tl.arange(0, BN)
    col_ok = rn < N
    for m in range(m0, m1):
        row_off = m * N
        off = row_off + rn
        xv = tl.load(x_ptr + off, mask=col_ok, other=0.0)
        yv = tl.load(y_ptr + off, mask=col_ok, other=0.0)
        rv = tl.maximum(xv, 0.0)
        tl.store(out_ptr + off, (rv == yv), mask=col_ok)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        M, N = x.shape[0], x.shape[1]
        BN = triton.next_power_of_2(N)
        progs = 256
        rows = (M + progs - 1) // progs
        if rows < 1:
            rows = 1
        _relu_eq_kernel[(progs,)](x, y, out, M, N, rows, BN=BN)
        return out
