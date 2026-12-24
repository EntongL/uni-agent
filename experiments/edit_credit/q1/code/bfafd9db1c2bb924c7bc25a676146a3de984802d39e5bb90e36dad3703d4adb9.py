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
    # Fused  expm1(silu(x @ W^T + b))  over a 2-D batch.
    #   x: (M, K)   W: (N, K)   b: (N,)   out: (M, N)
    # z[m,n] = dot_k x[m,k] * W[n,k] + b[n]
    # fp32 accumulation (matches torch's fp32-accum NPU matmul; avoids fp32
    # tl.dot blow-up) with the elementwise chain silu -> expm1 in fp32.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xb = tl.load(x_ptrs)
        wb = tl.load(w_ptrs)
        acc += tl.dot(xb.to(tl.bfloat16), tl.trans(wb.to(tl.bfloat16)))
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(b_ptr + offs_n).to(tl.float32)
    acc = acc + b[None, :]

    # SiLU(z) = z * sigmoid(z)
    z = acc * tl.sigmoid(acc)

    # expm1(z) = exp(z) - 1
    r = tl.exp(z) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_linear_expm1_kernel[grid](
            x, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
