import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_kernel(X, O, N, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    npg = tl.num_programs(0)
    for base in range(start, N, npg * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0)
        y = tl.maximum(tl.minimum(x, 1.0), 0.0)
        tl.store(O + offs, y, mask=m)


@triton.jit
def _linear_kernel(X, W, B, C, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(X + offs_m[:, None] * K + (k + offs_k)[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(W + offs_n[None, :] * K + (k + offs_k)[:, None],
                    mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty((out_features,), dtype=torch.float32))
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            bound = 1.0 / (in_features ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        M, K = x.shape[0], x.shape[1]
        N = self.out_features
        hc = torch.empty_like(x)
        N_elem = M * K
        HS = 1024
        _hardtanh_kernel[(256,)](x, hc, N_elem, BLOCK_SIZE=HS)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 64, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](hc, self.weight, self.bias, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)
        return out
