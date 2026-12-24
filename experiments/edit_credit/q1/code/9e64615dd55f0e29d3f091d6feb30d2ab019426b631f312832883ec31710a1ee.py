import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.sin(x), mask=mask)


@triton.jit
def _matmul_bias_kernel(A, W, B, C, M, N, K,
                        sam, sak, sbk, sbn, scm, scn,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = A + offs_m[:, None] * sam + offs_k[None, :] * sak
    w_ptrs = W + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BK * sak
        w_ptrs += BK * sbk
    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]
    c_ptrs = C + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(c_ptrs, acc)


@triton.jit
def _glu_kernel(y_ptr, out_ptr, M, K, BLOCK_K: tl.constexpr):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    a = tl.load(y_ptr + m * (2 * K) + offs, mask=mask)
    b = tl.load(y_ptr + m * (2 * K) + K + offs, mask=mask)
    tl.store(out_ptr + m * K + offs, a * tl.sigmoid(b), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = 2 * K
        dev = x.device
        sin_x = torch.empty_like(x)
        _sin_kernel[(triton.cdiv(x.numel(), 1024),)](x, sin_x, x.numel(), BLOCK_SIZE=1024)
        w = self.dense.weight
        b = self.dense.bias
        c = torch.empty((M, N), dtype=x.dtype, device=dev)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 32)
        _matmul_bias_kernel[(M // BM, N // BN)](
            sin_x, w, b, c, M, N, K,
            sin_x.stride(0), sin_x.stride(1),
            w.stride(0), w.stride(1),
            c.stride(0), c.stride(1),
            BM=BM, BN=BN, BK=BK)
        out = torch.empty((M, K), dtype=x.dtype, device=dev)
        _glu_kernel[(M,)](c, out, M, K, BLOCK_K=triton.next_power_of_2(K))
        return torch.flatten(out)
