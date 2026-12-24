import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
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
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(b_ptr + offs_n).to(acc.dtype)
    acc = acc + b[None, :]

    # SiLU(z) = z * sigmoid(z)
    z = acc
    s = tl.sigmoid(z)
    z = z * s

    # expm1(z) = exp(z) - 1
    r = tl.exp(z) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.w = nn.Parameter(torch.empty(in_features, in_features, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(in_features, dtype=torch.float32))
        self._init_params()

    def _init_params(self):
        n = self.in_features
        std = 1.0 / (n ** 0.5)
        with torch.no_grad():
            self.w.copy_(torch.empty_like(self.w).normal_(0.0, std))
            self.b.zero_()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_linear_expm1_kernel[grid](
            x, self.w, self.b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
