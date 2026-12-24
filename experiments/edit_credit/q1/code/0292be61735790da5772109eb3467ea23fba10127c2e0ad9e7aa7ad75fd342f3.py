import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _init_gaussian_kernel(x_ptr, n_elem, seed, BLOCK_SIZE: tl.constexpr):
    """Fill a flat tensor with deterministic pseudo-gaussian values."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    s = (seed + offs).to(tl.float32)
    u = tl.sin(s * 12.9898) * 43758.5453
    u = u - tl.floor(u)
    v = tl.sin(s * 78.233 + 1.7) * 12543.217
    v = v - tl.floor(v)
    g = tl.sqrt(-2.0 * tl.log(u + 1e-9)) * tl.cos(2.0 * 3.141592653589793 * v)
    g = g * 0.02 + 1e-3 * v
    tl.store(x_ptr + offs, g, mask=mask)


@triton.jit
def _gemm_tanh_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """y[m, n] = gelu(tanh(x[m,:] @ W[n,:]^T + b[n]))."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    t = tl.tanh(acc)
    h = t * 0.5 * (1.0 + tl.erf(t * 0.7071067811865475))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, h, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        in_features = input_features
        out_features = input_features
        self._in_features = in_features
        self._out_features = out_features

        w = torch.empty((out_features, in_features), dtype=torch.float32)
        b = torch.empty((out_features,), dtype=torch.float32)

        _init_gaussian_kernel[(triton.cdiv(in_features * out_features, 4096),)](
            w, in_features * out_features, 12345, BLOCK_SIZE=4096)
        _init_gaussian_kernel[(triton.cdiv(out_features, 4096),)](
            b, out_features, 67890, BLOCK_SIZE=4096)

        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.contiguous()
        x = x.to(torch.float32)
        M, K = x.shape
        N = self._out_features

        y = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BM = min(128, max(16, triton.next_power_of_2(M)))
        BN = min(128, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_tanh_gelu_kernel[grid](x, self.weight, self.bias, y, M, N, K,
                                     BM=BM, BN=BN, BK=BK)

        return y
