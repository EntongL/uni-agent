import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_and_kernel(X, EL, OUT,
                     E,
                     x_row_stride, x_col_stride,
                     out_row_stride, out_col_stride,
                     BLK_N: tl.constexpr, BLK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)
    offs_e = tl.arange(0, BLK_E)

    row_base = X + pid_m * x_row_stride
    col_ptrs = row_base + offs_n * x_col_stride
    x_vals = tl.load(col_ptrs)

    eq_any = tl.zeros((BLK_N,), dtype=torch.int1)
    for e0 in tl.range(0, E, BLK_E):
        ev = tl.load(EL + (e0 + offs_e) * 1)
        hit = tl.equal(x_vals[:, None], ev[None, :])
        eq_any = eq_any | tl.any(hit, 1)

    eq1 = tl.equal(x_vals, 1.0)
    res = tl.logical_and(eq1, eq_any)

    obase = OUT + pid_m * out_row_stride
    tl.store(obase + offs_n * out_col_stride, res)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        M, N = x.shape
        E = self.elements.numel()

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        x2 = x.contiguous()
        e2 = self.elements.contiguous().view(-1)

        BLK_N = 64
        BLK_E = 64

        grid = (M, triton.cdiv(N, BLK_N))
        _isin_and_kernel[grid](
            x2, e2, out,
            E,
            x2.stride(0), x2.stride(1),
            out.stride(0), out.stride(1),
            BLK_N=BLK_N, BLK_E=BLK_E,
        )
        return out
