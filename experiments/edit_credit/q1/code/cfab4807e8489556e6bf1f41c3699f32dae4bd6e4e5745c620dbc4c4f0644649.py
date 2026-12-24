import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        a = tl.clamp(a, 0.0, 1.0)
        b = tl.load(w_ptrs, mask=(offs_n[:, None] < N), other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bvals = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)
    acc = acc + bvals[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _pick_block(M, N, K):
    BM = min(64, max(16, triton.next_power_of_2(M)))
    BN = min(64, max(16, triton.next_power_of_2(N)))
    BK = min(32, max(16, triton.next_power_of_2(K)))
    return BM, BN, BK


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = _pick_block(M, N, K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](
            x, w, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
