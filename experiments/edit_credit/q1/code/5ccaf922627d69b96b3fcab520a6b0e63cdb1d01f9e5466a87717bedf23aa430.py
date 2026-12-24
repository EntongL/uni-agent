import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out[N] = sum_k x[k, n] * w[k, n] + bias[n]
    # x: [K, N] (x @ weight.T), weight: [N, K]
    n = tl.program_id(0)
    offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=n_mask[None, :], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None], other=0.0)
        acc += tl.sum(x * w, axis=0)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    tl.store(out_ptr + offs_n, acc + bias, mask=n_mask)


@triton.jit
def _adaptive_avg_pool1d_kernel(
    in_ptr, out_ptr,
    M, K, out_size,
    BLOCK_OUT: tl.constexpr,
):
    # in: [1, M*K] row-major == [M, K]; out: [out_size]
    # adaptive avg pool over the K dim:
    # bin o covers input range [o*K//out_size, (o+1)*K//out_size)
    o = tl.program_id(0)
    offs_o = o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    o_mask = offs_o < out_size
    lo = (offs_o * K) // out_size
    hi = ((offs_o + 1) * K) // out_size
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for m in range(0, M):
        for j in range(0, K):
            k = lo + j
            mask = (j < (hi - lo)) & o_mask
            val = tl.load(in_ptr + m * K + k, mask=mask, other=0.0)
            acc += val
    out = acc / M
    tl.store(out_ptr + offs_o, out, mask=o_mask)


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
        N = self.hidden_size
        K = self.input_size
        out_size = self.output_size
        M = x.shape[0]

        addmm_out = torch.empty((1, M * K), device=x.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_K = 64
        _addmm_kernel[(triton.cdiv(N, BLOCK_N),)](
            x, self.weight, self.bias, addmm_out,
            N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        pooled = torch.empty((out_size,), device=x.device, dtype=torch.float32)
        BLOCK_OUT = 64
        _adaptive_avg_pool1d_kernel[(triton.cdiv(out_size, BLOCK_OUT),)](
            addmm_out, pooled,
            M, K, out_size,
            BLOCK_OUT=BLOCK_OUT,
            num_warps=4,
        )
        return [addmm_out, pooled]
