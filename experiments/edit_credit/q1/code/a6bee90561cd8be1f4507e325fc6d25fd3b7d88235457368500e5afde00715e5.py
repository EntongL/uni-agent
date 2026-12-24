import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # out[m, n] = bias[n] + sum_k x[m, k] * w[n, k]
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _avgpool_kernel(
    x_ptr, out_ptr,
    M, N, out_N,
    BLOCK_N: tl.constexpr,
):
    # x: [M, N]; out[m, o] = mean over input columns in the o-th adaptive bin
    pid_m = tl.program_id(0)
    pid_o = tl.program_id(1)

    # adaptive bin boundaries
    start = (pid_o * N) // out_N
    end = ((pid_o + 1) * N) // out_N
    count = end - start

    offs_in = start + tl.arange(0, BLOCK_N)
    in_mask = offs_in < end
    vals = tl.load(x_ptr + pid_m * N + offs_in, mask=in_mask, other=0.0)
    result = tl.sum(vals.to(tl.float32), axis=0) / count
    tl.store(out_ptr + pid_m * out_N + pid_o, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, mat):
        M = x.shape[0]
        K = x.shape[1]
        N = self.hidden_size
        out_N = self.output_size

        h = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _addmm_kernel[grid](
            x, self.weight, self.bias, h,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        out = torch.empty((M, out_N), device=x.device, dtype=torch.float32)
        pool_grid = (M, out_N)
        _avgpool_kernel[pool_grid](
            h, out,
            M, N, out_N,
            BLOCK_N=128,
        )
        return out
