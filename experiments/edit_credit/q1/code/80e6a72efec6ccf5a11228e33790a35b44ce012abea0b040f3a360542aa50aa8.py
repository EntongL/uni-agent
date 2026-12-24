import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Linear (y = x @ W^T + b) -> sigmoid -> ceil.
# NO tl.dot: each program owns one input row m and a tile of output cols n,
# doing per-row GEMV via elementwise mul + tl.sum over K. High program parallelism
# (grid = M * cdiv(N,BN)) which this NPU backend needs; avoids slow emulated MMA.
# x: [M, K] row-major, W: [N, K] row-major (nn.Linear weight), b: [N]
# out[m, n] = ceil( sigmoid( sum_k x[m,k] * W[n,k] + b[n] ) )
@triton.jit
def _lin_sig_ceil_gemv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    n_mask = offs_n < N

    # x row base: x[m, :]
    x_row_base = x_ptr + pid_m * K
    # W tile base: W[n0, k0] laid as [BN, BK] -> ptr = w_ptr + offs_n[:,None]*K + offs_k[None,:]
    wt_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BN,), dtype=tl.float32)
    ksteps = tl.cdiv(K, BK)
    for _i in range(ksteps):
        kmask = offs_k < (K - _i * BK)
        xr = tl.load(x_row_base + offs_k, mask=kmask, other=0.0)  # [BK]
        wt = tl.load(wt_ptrs, mask=n_mask[:, None] & kmask[None, :], other=0.0)  # [BN, BK]
        acc += tl.sum(xr[None, :] * wt.to(tl.float32), 1)  # [BN]
        wt_ptrs += BK

    bvec = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bvec

    s = tl.sigmoid(acc)
    ce = tl.ceil(s)

    o_ptrs = out_ptr + pid_m * N + offs_n
    tl.store(o_ptrs, ce.to(out_ptr.dtype.element_ty), mask=n_mask)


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

        BN = 64
        BK = 64
        grid = (M, triton.cdiv(N, BN))
        _lin_sig_ceil_gemv_kernel[grid](
            x2d, weight, bias, out, M, N, K,
            BN=BN, BK=BK,
        )
        return out
