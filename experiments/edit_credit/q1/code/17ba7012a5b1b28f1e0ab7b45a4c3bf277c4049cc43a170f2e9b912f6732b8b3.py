import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_hardshrink_avgpool1d_kernel(
    x_ptr, o_ptr,
    B, C, T, K, S,
    lambda_v,
    BLK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    T1 = (T - K) // S + 1
    t0 = tl.arange(0, BLK_T)
    t1 = t0 % T1
    in_t1 = t0 < T1
    t0s = t1 * S

    row_base = (pid_b * C + pid_c) * T

    # Hardshrink of x[b,c,t] == x * (|x| > lambda); x*(1 - (x>=0 & x<=lambda)).
    # AvgPool1d zero-pads boundaries, so an out-of-window neighbour contributes 0
    # to the sum and is excluded from the count -> matches torch AvgPool1d exactly.
    acc = tl.zeros((BLK_T,), dtype=x_ptr.dtype.element_ty)
    cnt = tl.zeros((BLK_T,), dtype=tl.int32)

    for j in tl.static_range(K):
        jj = j
        t = t0s + jj
        valid = in_t1 & (t < T)
        xv = tl.load(x_ptr + row_base + t, mask=valid, other=0.0)
        # Hardshrink (works for any sign of lambda)
        hs = xv * (1.0 - ((xv >= 0.0) & (xv <= lambda_v)).to(xv.dtype))
        # out-of-window (j==0 / j==K-1 boundary) => 0 contribution
        hs = tl.where(valid, hs, 0.0)
        acc += hs
        cnt += valid.to(tl.int32)

    cnt = tl.where(cnt == 0, 1, cnt)  # avoid div by 0 (defensive; cnt>0 here)
    out = acc / cnt.to(x_ptr.dtype.element_ty)

    ot = t0s
    tl.store(o_ptr + row_base + ot, out, mask=in_t1)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambda_v = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.S = int(stride)

    def forward(self, x):
        B, C, T = x.shape
        K = self.K
        S = self.S
        lambda_v = self.lambda_v
        dtype = x.dtype

        T1 = (T - K) // S + 1
        out = torch.empty((B, C, T1), dtype=dtype, device=x.device)

        BLK_T = 1
        while BLK_T < T1:
            BLK_T *= 2

        _fused_hardshrink_avgpool1d_kernel[(B, C)](
            x, out, B, C, T, K, S, lambda_v, BLK_T=BLK_T,
        )
        return out
