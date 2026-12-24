import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_transpose_fwd(
    x_ptr, out_ptr,
    N, M, K, O,          # x:(N,K,M) contiguous; out:(N,O,M)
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

    lx_ok = (lv >= 0) & (lv < K)
    contrib = (lv >= start_win) & (lv < start_win + ks) & lx_ok   # (KMAX,)
    in_off = base_in + lv[:, None] * M + m[None, :]              # (KMAX, MBLK)
    mask2d = (lv[:, None] < K) & mv[None, :]
    xv = tl.load(x_ptr + in_off, mask=mask2d, other=0.0)         # (KMAX, MBLK)

    cmask = contrib[:, None] & mv[None, :]
    num = tl.sum(tl.where(cmask, xv, 0.0), 0)                    # (MBLK,) valid-l sum only
    # Golden AvgPool1d (CANN/torch on this stack) divides by kernel_size, not valid count.
    res = num / float(ks)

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

        # window(l) reaches at most (O-1)*st - pad + ks - 1; cover with KMAX rows
        need_hi = (O - 1) * st - pad + ks        # exclusive upper l bound touched
        KMAX = triton.next_power_of_2(max(1, min(K, need_hi), ks))
        MBLK = triton.next_power_of_2(max(1, M))

        grid = (N * O,)
        _avgpool_transpose_fwd[grid](
            x, out,
            N, M, K, O,
            ks, st, pad,
            MBLK=MBLK, KMAX=KMAX,
        )
        return out
