import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        bmat = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(bmat), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(b_ptr + offs_n).to(tl.float32)
    acc += bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


@triton.jit
def _tanh_logical_kernel(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    h_ptrs = h_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w2_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(h_ptrs)
        bmat = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(bmat), acc)
        h_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b2_ptr + offs_n).to(tl.float32)
    acc += bias[None, :]

    res = (acc > 0) & (acc < 1)
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size

        torch.manual_seed(0)
        scale1 = (2.0 / input_size) ** 0.5
        self.w1 = torch.randn(intermediate_size, input_size) * scale1
        self.b1 = torch.zeros(intermediate_size)
        scale2 = (2.0 / intermediate_size) ** 0.5
        self.w2 = torch.randn(input_size, intermediate_size) * scale2
        self.b2 = torch.zeros(input_size)

    def forward(self, x):
        x = x.contiguous().float()
        M, K = x.shape
        N = self.intermediate_size

        h = torch.empty(M, N, device=x.device, dtype=torch.float32)
        BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 32
        grid1 = (M // BLOCK_M, N // BLOCK_N)
        _linear_kernel[grid1](
            x, self.w1, self.b1, h,
            M, N, K,
            x.stride(0), x.stride(1),
            self.w1.stride(0), self.w1.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        # in-place tanh on h (h is contiguous float32)
        M, N2 = h.shape
        total = M * N2
        BLOCK = 256
        grid2 = (triton.cdiv(total, BLOCK),)
        _tanh_inplace_kernel[grid2](h, total, BLOCK=BLOCK)

        N_out = K
        K2 = N
        out = torch.empty(M, N_out, device=x.device, dtype=torch.bool)
        grid3 = (M // BLOCK_M, N_out // BLOCK_N)
        _tanh_logical_kernel[grid3](
            h, self.w2, self.b2, out,
            M, N_out, K2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out


@triton.jit
def _tanh_inplace_kernel(h_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    v = tl.load(h_ptr + idx, mask=mask)
    r = tl.math.tanh(v)
    tl.store(h_ptr + idx, r, mask=mask)
