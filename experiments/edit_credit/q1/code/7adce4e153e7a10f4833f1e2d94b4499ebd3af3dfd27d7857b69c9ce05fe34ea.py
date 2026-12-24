import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)  # Hardtanh(min=0,max=1), idempotent
        w = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight  # [N, K] row-major, stride (K, 1)
        b = self.linear.bias    # [N]
        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 32
        _hardtanh_linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, out, M, K, N, BM=BM, BN=BN, BK=BK,
        )
        return out
