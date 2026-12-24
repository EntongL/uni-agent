import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_pool_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K, out_size,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out[m, j] = mean_{n in block j} ( bias[n] + sum_k x[m,k] * w[n,k] )
    # x:[M,K], w:[N,K], bias:[N], out:[M,out_size]
    m = tl.program_id(0)
    j = tl.program_id(1)
    block = N // out_size  # hidden rows per output

    offs_n = j * block + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m * K + offs_k)  # [BLOCK_K]
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None], other=0.0)  # [BLOCK_N, BLOCK_K]
        acc += tl.sum(w * x[None, :], axis=1)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    row = acc + bias  # [BLOCK_N]
    total = tl.sum(tl.where(n_mask, row, 0.0), axis=0)
    tl.store(out_ptr + m * out_size + j, total / block)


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
        N = self.hidden_size
        K = self.input_size
        out_size = self.output_size
        block = N // out_size

        out = torch.empty((M, out_size), device=x.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_K = 64
        _addmm_pool_kernel[(M, out_size)](
            x, self.weight, self.bias, out,
            M, N, K, out_size,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
