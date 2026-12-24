import torch
import triton
import triton.language as tl


@triton.jit
def _round_triu_kernel(X, Out,
                       M, N,
                       diag,
                       scale,        # 10**decimals
                       inv_scale,    # 10**-decimals
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mask_m = rm < M
    mask_n = rn < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptrs = X + rm[:, None] * N + rn[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # torch.round(x, decimals=d) == round(x * 10**d) * 10**-d  (round half to even)
    xs = x * scale
    fl = tl.floor(xs)
    frac = xs - fl                      # frac in [0,1)
    up_even = ((fl + 1.0) % 2.0) == 0.0
    rint = tl.where(frac > 0.5, fl + 1.0,
                    tl.where(frac < 0.5, fl,
                             tl.where(up_even, fl + 1.0, fl)))
    xr = rint * inv_scale

    # torch.triu(x, diagonal=diag): keep (i,j) if j - i >= diag
    triu_mask = rn[None, :] >= (rm[:, None] + diag)

    res = tl.where(triu_mask, xr, 0.0)
    tl.store(Out + rm[:, None] * N + rn[None, :], res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = rounding_decimals
        self.lower_diagonal_elements = lower_diagonal_elements

    def forward(self, x):
        xf = x.contiguous()
        M = int(xf.shape[0])
        N = int(xf.shape[1])
        out = torch.empty_like(xf)

        d = self.rounding_decimals
        scale = float(10 ** d) if d != 0 else 1.0
        inv_scale = 1.0 / scale

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _round_triu_kernel[grid](xf, out, M, N,
                                 self.lower_diagonal_elements,
                                 scale, inv_scale, BM=BM, BN=BN)
        return out
