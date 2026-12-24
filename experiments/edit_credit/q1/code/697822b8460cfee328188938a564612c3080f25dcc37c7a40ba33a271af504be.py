import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_forward(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < N
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, BK):
        offs_kk = k0 * BK + offs_k
        k_mask = offs_kk < K

        x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_kk[None, :] * stride_xk
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        # tanh via exp: (e^{2x} - 1) / (e^{2x} + 1); then hardswish(x) = x * relu6(x+3)/6
        e2 = tl.exp(2.0 * x)
        x = (e2 - 1.0) / (e2 + 1.0)
        x = x * tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0) / 6.0

        w_ptrs = W_ptr + offs_n[None, :] * stride_wn + offs_kk[:, None] * stride_wk
        w = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)

        acc += tl.dot(x, w)

    b_ptrs = B_ptr + offs_n
    b = tl.load(b_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _pow2_ge(v, lo):
    p = lo
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = _pow2_ge(M, 16)
        BN = _pow2_ge(N, 16)
        BK = _pow2_ge(K, 16)
        if BK > 128:
            BK = 128

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_forward[grid](
            x, w, b, out,
            N, K,
            BM, BN, BK,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
