import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))


@triton.jit
def _tanh_kernel(X_ptr, Y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(Y_ptr + offs, y, mask=mask)


def _launch_matmul(a, b, c, M, N, K):
    BM = min(triton.next_power_of_2(M), 128)
    BN = min(triton.next_power_of_2(N), 128)
    BK = min(triton.next_power_of_2(K), 64)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK,
    )


def _launch_tanh(x, y, n_elements):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        w = self.weight
        b = self.bias
        if b is not None:
            w = w.t().contiguous()
            b = b.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _launch_matmul(x, w, y, M, N, K)

        if b is not None:
            _launch_tanh(y, y, M * N)
            y += b

        y, _ = torch.sort(y)
        return y
