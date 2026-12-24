import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr,
    y_ptr,
    S,            # repeat_interleave repeats
    K,            # last (contiguous) dim N
    R,            # M = rows along sort dim
    KS,           # K * S  (pow2)  = total length along sort dim
    BLOCK_R: tl.constexpr,   # pow2 >= M
    BLOCK_K: tl.constexpr,   # pow2 >= K
    BLOCK_KS: tl.constexpr,  # pow2 >= K*S
):
    pid = tl.program_id(0)
    f = pid % K
    b = pid // K

    # x reshaped [B, K, R*K] contiguous: dim0 stride R*K*S, dim1 stride R*K, dim2 stride 1
    x_base = x_ptr + b * (R * K * S) + f * (R * K)
    # y reshaped [B, K, R*S] contiguous: dim0 stride R*S*K, dim1 stride R*S, dim2 stride 1
    y_base = y_ptr + b * (R * S * K) + f * (R * S)

    r = tl.arange(0, BLOCK_R)
    k = tl.arange(0, BLOCK_K)
    ks = tl.arange(0, BLOCK_KS)

    # x[b, f, r, k]
    xv = tl.load(x_base + r[:, None] * K + k[None, :])          # [R, K]

    # rep[r, ks] = x[b, f, r, ks // S]  when  ks // S < R  else 0
    ks_src = ks[None, :] // S                                   # [1, KS]
    xrow = tl.broadcast_to(xv, (BLOCK_R, BLOCK_KS))             # [R, KS]
    rep = tl.where(ks_src < BLOCK_R, xrow, 0.0)                 # [R, KS]

    # sort along axis 1 (size BLOCK_KS, pow2); masked positions (0.0) sort to the front
    rep_sorted = tl.sort(rep, dim=1)                            # [R, KS]

    # -> [K, S] contiguous, store into y[b, f, k, s]
    y2 = tl.reshape(rep_sorted, (BLOCK_K, BLOCK_KS // BLOCK_K))
    s = tl.arange(0, BLOCK_KS // BLOCK_K)
    tl.store(y_base + k[:, None] * S + s[None, :], y2)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        orig = x
        S = self.repeat_interleave_repeats
        x = x.reshape(orig.shape[0], orig.shape[1], -1)
        B, K, RKn = x.shape
        R = RKn // S
        KS = R * S
        y = torch.empty((B, K, KS), device=x.device, dtype=x.dtype)

        BR = _next_pow2(R)
        BK = _next_pow2(K)
        BKS = _next_pow2(KS)
        grid = (B * K,)
        _repeat_interleave_sort_kernel[grid](
            x, y, S, K, R, KS,
            BLOCK_R=BR, BLOCK_K=BK, BLOCK_KS=BKS,
        )
        return y.reshape(orig.shape[0], orig.shape[1], KS, orig.shape[3])
