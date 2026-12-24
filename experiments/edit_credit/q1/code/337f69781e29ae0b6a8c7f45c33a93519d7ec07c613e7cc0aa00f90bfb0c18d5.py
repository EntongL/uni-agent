import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _logical_and_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = (x > 0) & (x < 1)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        # Match reference: fc1, tanh, fc2, logical_and(x>0, x<1)
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def _linear(self, x, linear, out):
        M, K = x.shape
        N = linear.weight.shape[0]
        BM = min(32, triton.next_power_of_2(M))
        BN = min(32, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_kernel[grid](
            x, linear.weight, linear.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK, num_warps=4,
        )
        return out

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        x = x.reshape(-1, self.input_size)
        M, K = x.shape
        inter = self.intermediate_size

        h1 = torch.empty(M, inter, device=dev, dtype=dtype)
        self._linear(x, self.fc1, h1)

        h1t = torch.empty(M, inter, device=dev, dtype=dtype)
        n1 = M * inter
        _tanh_kernel[(triton.cdiv(n1, 128),)](h1, h1t, n1, BLOCK=128)

        h2 = torch.empty(M, K, device=dev, dtype=dtype)
        self._linear(h1t, self.fc2, h2)

        out = torch.empty(M, K, device=dev, dtype=torch.bool)
        n2 = M * K
        _logical_and_kernel[(triton.cdiv(n2, 128),)](h2, out, n2, BLOCK=128)
        return out
