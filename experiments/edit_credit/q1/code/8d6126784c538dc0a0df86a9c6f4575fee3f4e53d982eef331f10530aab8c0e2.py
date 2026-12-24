import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_f32_kernel(
    src, dst, numel, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)


@triton.jit
def _gemm_tanh_pow_kernel(
    x_ptr,          # (M, K) fp32 contiguous
    W_ptr,          # nn.Linear.weight (N, K) contiguous, weight[i*K+k]
    b_ptr,          # (N,) fp32
    out_ptr,        # (M, N) fp32
    M, N, K,
    strideWnk,      # nn.Linear row stride == K for contiguous weight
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
        xk = tl.load(x_ptrs)                       # (BM, BK)
        wk = tl.load(W_ptrs)                       # (BK, BN)
        acc += tl.dot(xk, wk)
        x_ptrs += BK
        W_ptrs += BK

    b = tl.load(b_ptrs)
    acc += b[None, :]

    e = tl.exp(2.0 * acc)
    t = (e - 1.0) / (e + 1.0)
    r = tl.math.pow(t, exponent)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.linear = nn.Linear(in_features, out_features)
        self._bufs = {}

    def _get_bufs(self, dev, M, N, K, BM, BN, BK):
        key = (dev, M, N, K, BM, BN, BK)
        if key not in self._bufs:
            self._bufs[key] = {
                "xf": torch.empty(M, K, device=dev, dtype=torch.float32),
                "out": torch.empty(M, N, device=dev, dtype=torch.float32),
            }
        return self._bufs[key]

    def forward(self, x):
        xf = x.float()
        M, K = xf.shape
        N = self.out_features
        exponent = float(self.exponent)
        dev = xf.device

        weight = self.linear.weight
        bias = self.linear.bias
        strideWnk = weight.stride(0)

        BM, BN, BK = 32, 32, 32

        bufs = self._get_bufs(dev, M, N, K, BM, BN, BK)
        xf_buf = bufs["xf"]
        out_buf = bufs["out"]

        _copy_f32_kernel[(triton.cdiv(M * K, 512),)](x, xf_buf, M * K, BLOCK=512)

        grid = (M // BM, N // BN)
        _gemm_tanh_pow_kernel[grid](
            xf_buf, weight, bias, out_buf,
            M, N, K,
            strideWnk,
            exponent,
            BM=BM, BN=BN, BK=BK,
        )
        return out_buf
