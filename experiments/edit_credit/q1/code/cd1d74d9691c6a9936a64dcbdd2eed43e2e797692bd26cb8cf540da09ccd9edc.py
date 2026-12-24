import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_pool_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, K, out_size,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Fused kernel computing addmm result rows then adaptive avg pool1d.
    # addmm: r[n] = bias[n] + sum_k x[k, n] * w[n, k]   (x:[K,N], w:[N,K])
    # pool: out[j] = mean over rows n in block j of r[n]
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
    row = acc + bias  # [BLOCK_N]

    # adaptive avg pool: output_size = N // out_size
    osize = out_size
    block = N // osize  # rows per output
    j = n // block
    lane = n % block
    # gather all rows in this output block
    base = j * block
    offs_block = base + tl.arange(0, BLOCK_N)
    # sum across the block via reduction over the BLOCK_N lanes we hold
    # Only the program where lane == block_start contributes its acc.
    # Simpler: each program accumulates its own row into a shared out via
    # atomic-free approach: compute per-output sum by having one program per
    # output block reduce. Instead do a two-level: this kernel just stores rows
    # and a second pass pools. To keep single kernel, use tl.atomic_add.
    tl.atomic_add(out_ptr + j, tl.sum(tl.where(n_mask, row, 0.0), axis=0))


@triton.jit
def _finalize_kernel(out_ptr, osize, count, BLOCK: tl.constexpr):
    # divide accumulated sums by count
    offs = tl.arange(0, BLOCK)
    m = offs < osize
    v = tl.load(out_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, v / count, mask=m)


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
        count = N // out_size  # rows per output block

        out = torch.zeros((out_size,), device=x.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_K = 64
        _addmm_pool_kernel[(triton.cdiv(N, BLOCK_N),)](
            x, self.weight, self.bias, out,
            N, K, out_size,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        _finalize_kernel[(triton.cdiv(out_size, 64),)](
            out, out_size, count,
            BLOCK=64,
        )
        return out
