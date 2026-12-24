import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(A_ptr, B_ptr, C_ptr, bias_ptr,
                M, N, K,
                stride_am, stride_ak,
                stride_bk, stride_bn,
                stride_cm, stride_cn,
                RELU: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk
    bias = tl.load(bias_ptr + offs_n)
    acc += bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc)


@triton.jit
def _cosine_kernel(a_ptr, b_ptr, out_ptr, D, eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    av = tl.load(a_ptr + row * D + offs, mask=mask, other=0.0)
    bv = tl.load(b_ptr + row * D + offs, mask=mask, other=0.0)
    dot = tl.sum(av * bv)
    na = tl.sqrt(tl.sum(av * av))
    nb = tl.sqrt(tl.sum(bv * bv))
    val = tl.where(na * nb > eps, dot / (na * nb), dot)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.in_dim = input_shape[1]
        self.out_dim = output_size
        self.register_buffer('w1', torch.randn(256, self.in_dim) * 0.02)
        self.register_buffer('b1', torch.zeros(256))
        self.register_buffer('w2', torch.randn(128, 256) * 0.02)
        self.register_buffer('b2', torch.zeros(128))
        self.register_buffer('w3', torch.randn(self.out_dim, 128) * 0.02)
        self.register_buffer('b3', torch.zeros(self.out_dim))
        self._eps = 1e-8

    def _gemm(self, X, W, bias, relu):
        M, K = X.shape
        N = W.shape[0]
        Xc = X.contiguous()
        C = torch.empty((M, N), device=X.device, dtype=torch.float32)
        BM = min(16, max(8, triton.next_power_of_2(M)))
        BN = min(32, max(8, triton.next_power_of_2(N)))
        BK = min(32, max(8, triton.next_power_of_2(K)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fwd_kernel[grid](Xc, W, C, bias, M, N, K,
                          Xc.stride(0), Xc.stride(1),
                          W.stride(0), W.stride(1),
                          C.stride(0), C.stride(1),
                          RELU=relu, BM=BM, BN=BN, BK=BK)
        return C

    def _mlp(self, x):
        d1 = self._gemm(x, self.w1, self.b1, True)
        d2 = self._gemm(d1, self.w2, self.b2, True)
        d3 = self._gemm(d2, self.w3, self.b3, False)
        return d3

    def forward(self, x1, x2):
        B = x1.shape[0]
        a = self._mlp(x1)
        b = self._mlp(x2)
        out = torch.empty(B, device=x1.device, dtype=torch.float32)
        BD = max(16, triton.next_power_of_2(self.out_dim))
        _cosine_kernel[(B,)](a, b, out, self.out_dim, self._eps, BD)
        return out
