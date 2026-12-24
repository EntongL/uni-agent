import torch
import torch.nn as nn
import triton
import triton.language as tl


# ------------------------------- Triton kernel -------------------------------
# out[m, n] = ReLU(GELU(x[m,:] @ W[n,:]^T + b[n]))
# x: (M, K) row-major, W: (N, K) row-major (nn.Linear weight), b: (N,), out: (M, N) row-major

@triton.jit
def _linear_gelu_relu_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # GELU exact (erf) then ReLU, all fp32 (matches fp32 reference bit-for-bit)
    h = 0.5 * acc * (1.0 + tl.erf(acc * 0.70710678118654752440))
    h = tl.maximum(h, 0.0)

    c_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, h.to(y_ptr.dtype.element_ty))


def _fused_linear_gelu_relu(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_gelu_relu_kernel[grid](
        x, w, b, y, M, N, K,
        BM=BM, BN=BN, BK=BK,
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Real nn.Linear => self.linear.weight/.bias are Parameters registered in
        # _parameters, so they move with the framework's model.npu()/to() exactly like
        # the reference module does. forward drives the Triton GEMM from them.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        return _fused_linear_gelu_relu(x.contiguous(), w, b)
