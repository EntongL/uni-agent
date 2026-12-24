import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_addmm_pool_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, K, out_size,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Single fused kernel: addmm then adaptive avg pool1d over the K dim.
    # addmm: hidden[n] = bias[n] + sum_k x[k, n] * w[n, k]   (x:[K,N], w:[N,K])
    # The kernel writes:
    #   out[:, n] = hidden[n]                       (the pre-pool [1, K] row)
    # and accumulates the adaptive avg pool over the K dim:
    #   bin(o) = [o*K//out_size, (o+1)*K//out_size), out[o] = mean(bin(o))
    # grid is over N (hidden) programs.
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
    hidden = acc + bias
    # primary output: pre-pool row [1, N]
    tl.store(out_ptr + offs_n, hidden, mask=n_mask)
    # each hidden element n belongs to output bin n*out_size//K
    o = (offs_n * out_size) // K
    tl.atomic_add(out_ptr + N + o, hidden / K, mask=n_mask)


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

        buf = torch.zeros((N + out_size,), device=x.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_K = 64
        _fused_addmm_pool_kernel[(triton.cdiv(N, BLOCK_N),)](
            x, self.weight, self.bias, buf,
            N, K, out_size,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return buf[:N].reshape(1, N)
