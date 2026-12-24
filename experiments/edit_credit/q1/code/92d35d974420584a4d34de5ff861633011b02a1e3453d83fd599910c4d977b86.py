import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_tanh_pow_kernel(
    x_ptr,          # (M, K) fp32
    w2_ptr,         # (N, K) fp32  W2[i,k] = linear.weight[k, i]
    b_ptr,          # (N,) fp32
    out_ptr,        # (M, N) fp32
    M, N, K,
    exponent,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        xk = tl.load(x_ptrs)
        wk = tl.load(w2_ptrs)
        acc += tl.dot(xk, tl.trans(wk))
        x_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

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

    def _get_bufs(self, dev, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K):
        key = (dev, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K)
        if key not in self._bufs:
            self._bufs[key] = {
                "x": torch.empty(M, K, device=dev, dtype=torch.float32),
                "w2": torch.empty(N, K, device=dev, dtype=torch.float32),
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

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32

        bufs = self._get_bufs(dev, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K)
        x_buf = bufs["x"]
        w2_buf = bufs["w2"]
        out_buf = bufs["out"]

        x_buf.copy_(xf)
        w2_buf.copy_(weight.t().contiguous())

        grid = (M // BLOCK_M, N // BLOCK_N)
        _gemm_tanh_pow_kernel[grid](
            x_buf, w2_buf, bias, out_buf,
            M, N, K,
            exponent,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out_buf
