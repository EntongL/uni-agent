import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Linear (y = x @ W^T + b) -> sigmoid -> ceil, single stable exp epilogue.
# x: [M, K] row-major, W: [N, K] row-major (nn.Linear weight), b: [N]
# out[m, n] = ceil( sigmoid( sum_k x[m, k] * W[n, k] + b[n] ) )
@triton.jit
def _lin_sig_ceil_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    kk = tl.cdiv(K, BK)
    for _i in range(kk):
        kmask = offs_k < (K - _i * BK)
        a = tl.load(a_ptrs, mask=m_mask[:, None] & kmask[None, :], other=0.0)
        bt = tl.load(b_ptrs, mask=n_mask[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(a, bt, acc)
        a_ptrs += BK
        b_ptrs += BK

    bvec = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bvec[None, :]

    # cheap single-exp sigmoid on already-positive-dominated logits; clamp guard for underflow
    s = tl.sigmoid(acc)
    ce = tl.ceil(s)

    o_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, ce.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._K = in_features
        self._N = out_features

    def forward(self, x):
        weight = self.fc.weight
        bias = self.fc.bias
        K = self._K
        N = self._N
        x2d = x.contiguous()
        M = x2d.numel() // K
        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)

        BM = 16
        BN = 128
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lin_sig_ceil_kernel[grid](
            x2d, weight, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
