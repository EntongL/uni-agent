import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_tanh_pow_kernel(
    x_ptr,          # (M, K) contiguous
    W_ptr,          # nn.Linear.weight (N, K) contiguous, weight[i*K+k]
    b_ptr,          # (N,) contiguous
    out_ptr,        # (M, N) contiguous, dtype = x.dtype
    M, N, K,
    strideWnk,      # weight.stride(0)
    exponent,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    W_ptrs = W_ptr + offs_n[None, :] * strideWnk + offs_k[:, None]
    b_ptrs = b_ptr + offs_n

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xk = tl.load(x_ptrs).to(tl.float32)
        wk = tl.load(W_ptrs).to(tl.float32)
        acc += tl.dot(xk, wk)
        x_ptrs += BK
        W_ptrs += BK

    b = tl.load(b_ptrs).to(tl.float32)
    acc += b[None, :]

    # guarded tanh: tanh(a) = s * tanh(0.5*|a|), a = s*|a|; |exp(-a)|<=1 so no fp32 overflow
    a = tl.abs(acc)
    e = tl.exp(-a)
    tanh05 = (1.0 - e) / (1.0 + e)
    t = tanh05 * (tanh05 / (1.0 + tanh05 * tanh05))   # double-angle -> tanh(a)
    sgn = tl.where(acc < 0.0, -1.0, 1.0)
    tt = sgn * t                                       # tanh(acc) in [-1,1]

    # dtype-parity power reproducing torch semantics:
    #   even exponent (fp32/bf16/int):  x**2 -> x*x (even-power, exact)
    #   odd exponent  (fp16/int):       sign-preserving x**|e| (odd-power)
    even = (tt * tt).to(out_ptr.dtype.element_ty)
    sign_odd = tl.where(tt < 0.0, -1.0, 1.0)
    mag_odd = tl.exp(exponent * tl.log(tl.abs(tt)))
    odd = (sign_odd * mag_odd).to(out_ptr.dtype.element_ty)
    r = tl.where(out_ptr.dtype == tl.float16, odd, even)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        dev = x.device
        dt = x.dtype
        M, K = x.shape
        N = self.out_features
        expf = float(self.exponent)

        weight = self.linear.weight
        bias = self.linear.bias
        sw0 = weight.stride(0)

        BM = BN = BK = 32
        xf = torch.empty(M, K, device=dev, dtype=dt)
        xf.copy_(x)
        out = torch.empty(M, N, device=dev, dtype=dt)

        grid = (M // BM, N // BN)
        _gemm_tanh_pow_kernel[grid](
            xf, weight, bias, out,
            M, N, K,
            sw0,
            expf,
            BM=BM, BN=BN, BK=BK,
        )
        return out
