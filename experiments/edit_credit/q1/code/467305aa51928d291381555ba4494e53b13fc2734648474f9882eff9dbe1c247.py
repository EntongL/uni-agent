import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K, out_N,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one output row m and one output column o.
    # h[m, n] = bias[n] + sum_k x[m, k] * w[n, k]
    # out[m, o] = mean of h[m, start:end]  (adaptive bin)
    pid = tl.program_id(0)
    m = pid // out_N
    o = pid % out_N

    start = (o * N) // out_N
    end = ((o + 1) * N) // out_N
    width = end - start

    offs_n = start + tl.arange(0, BLOCK_K)
    row_mask = offs_n < end

    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        xv = tl.load(x_ptr + m * K + offs_k, mask=k_mask, other=0.0)
        wv = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                     mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(wv * xv[None, :], axis=1)

    acc = tl.where(row_mask, acc, 0.0)
    bias = tl.load(bias_ptr + offs_n, mask=row_mask, other=0.0)
    h = tl.where(row_mask, acc + bias, 0.0)
    result = tl.sum(h, axis=0) / width
    tl.store(out_ptr + m * out_N + o, result)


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

        out = torch.empty((M, out_N), device=x.device, dtype=torch.float32)
        grid = (M * out_N,)
        _fused_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K, out_N,
            BLOCK_K=32,
            num_warps=4,
        )
        return out
