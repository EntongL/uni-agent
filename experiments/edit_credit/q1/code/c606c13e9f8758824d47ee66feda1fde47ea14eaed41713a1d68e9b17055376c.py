import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_transpose_fwd(
    x_ptr, out_ptr,
    N, M, K, O,          # x:(N,K,M); out:(N,O,M)
    ks, stride_, pad,
    MBLK: tl.constexpr,
    KMAX: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % O
    n = pid // O
    base_in = n * (K * M)          # x[n, l, m]
    base_out = n * (O * M) + o * M
    start_win = o * stride_ - pad  # valid l: start_win <= l < start_win + ks

    m = tl.arange(0, MBLK)
    mv = m < M
    lv = tl.arange(0, KMAX)

    # gather valid l rows into a (KMAX, MBLK) tile
    lx_ok = (lv >= 0) & (lv < K)
    contrib = (lv >= start_win) & (lv < start_win + ks) & lx_ok   # (KMAX,)
    in_off = base_in + lv[:, None] * M + m[None, :]              # (KMAX, MBLK)
    mask2d = (lv[:, None] < K) & mv[None, :]
    xv = tl.load(x_ptr + in_off, mask=mask2d, other=0.0)         # (KMAX, MBLK)

    cmask = contrib[:, None] & mv[None, :]
    num = tl.sum(tl.where(cmask, xv, 0.0), 0)                    # (MBLK,)
    den = tl.sum(tl.where(cmask, 1.0, 0.0), 0)                   # (MBLK,)
    den_safe = tl.where(den == 0, 1.0, den)
    res = num / den_safe
    res = tl.where(den == 0, 0.0, res)

    tl.store(out_ptr + base_out + m, res, mask=mv)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = int(in_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x):
        N, K, M = x.shape
        ks, st, pad = self.kernel_size, self.stride, self.padding
        Lpad = K + 2 * pad
        O = (Lpad - ks) // st + 1
        out = torch.empty((N, O, M), device=x.device, dtype=x.dtype)

        MBLK = triton.next_power_of_2(max(1, M))
        if MBLK > 256:
            MBLK = triton.next_power_of_2(min(triton.cdiv(M, 1), 256))
        KMAX = max(1, K)
        # ensure kernel window fully represented: need lv range to reach start_win+ks
        KMAX = max(KMAX, ks + 1)
        KMAX = triton.next_power_of_2(KMAX)

        grid = (N * O,)
        _avgpool_transpose_fwd[grid](
            x, out,
            N, M, K, O,
            ks, st, pad,
            MBLK=MBLK, KMAX=KMAX,
        )
        return out
