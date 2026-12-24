import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Fixed-grid GEMM: launch 2D tile grid; each program computes one [BM, BN]
    # output tile with an fp32 K-loop.  out[m, n] = sum_k x[m, k] * W[n, k] + b[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # x: [M, K] fp32 row-major ; W: [N, K] fp32 row-major (nn.Linear weight layout)
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)              # [BM, BK] fp32
        b = tl.load(b_ptrs)              # [BN, BK] fp32
        acc = tl.dot(a, tl.trans(b), acc)  # [BM, BN] fp32 accumulate
        a_ptrs += BK
        b_ptrs += BK

    bval = tl.load(b_ptr + offs_n).to(tl.float32)   # [BN] bias (the '+bias')
    acc += bval[None, :]

    # GELU (exact tanh form, float32)
    inner = 0.7978845608028654 * (acc + 0.044715 * (acc * acc * acc))
    y = acc * 0.5 * (1.0 + tl.math.tanh(inner))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Reference signature: forward(self, x) -> linear(x) -> gelu -> +bias
        x = x.contiguous()
        W = self.linear.weight.to(x.device).contiguous()
        b = self.bias.to(x.device).to(x.dtype).contiguous()
        M, K = x.shape
        N = W.shape[0]

        out = x.new_zeros((M, N))

        BM = 16 if M < 16 else 64
        BN = 32 if N < 32 else 64
        BK = 32 if K < 32 else 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_add_kernel[grid](
            x, W, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
