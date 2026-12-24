import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, K,
    stride_xn, stride_xk,
    stride_wn, stride_wk,
    out_cols,
    BLOCK_N: tl.constexpr, BLOCK_O: tl.constexpr,
):
    # out[n, o] = bias[n] + (1/seg) * sum_{k in window(o)} sum_i x[i,k]*weight[n,i]
    # window(o) = [o*seg, (o+1)*seg), seg = K // out_cols
    n_offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    o_offs = tl.program_id(1) * BLOCK_O + tl.arange(0, BLOCK_O)
    n_mask = n_offs < N
    o_mask = o_offs < out_cols
    seg = K // out_cols
    kk = tl.arange(0, 256)
    acc = tl.zeros((BLOCK_N, BLOCK_O), dtype=x_ptr.dtype.element_ty)
    for i in range(0, K):
        w = tl.load(weight_ptr + n_offs * stride_wn + i * stride_wk,
                    mask=n_mask, other=0.0)
        # 1D load of the whole row x[i, :] -> shape (256,)
        xrow = tl.load(x_ptr + i * stride_xk + kk * stride_xn,
                       mask=kk < K, other=0.0)
        # 2D window indicator [BLOCK_O, 256]
        kmask = (kk[None, :] >= o_offs * seg[:, None]) & \
                (kk[None, :] < (o_offs + 1) * seg[:, None])
        # window sum per output column -> (BLOCK_O,)
        wsum = tl.sum(tl.where(kmask, xrow[None, :], 0.0), axis=1)
        acc += w[:, None] * wsum[None, :]
    bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0)
    acc = acc / seg + bias[:, None]
    tl.store(out_ptr + n_offs[:, None] * out_cols + o_offs[None, :], acc,
             mask=n_mask[:, None] & o_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(output_size)

    def forward(self, x, mat):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        hidden_size = self.bias.shape[0]
        output_size = self.output_size
        dev = x.device

        out = torch.empty((hidden_size * output_size,), device=dev, dtype=x.dtype)
        BLOCK_N = 32
        BLOCK_O = 64
        grid = (triton.cdiv(hidden_size, BLOCK_N), triton.cdiv(output_size, BLOCK_O))
        _fused_kernel[grid](
            x, self.weight, self.bias, out,
            hidden_size, input_size,
            x.stride(0), x.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            output_size,
            BLOCK_N=BLOCK_N, BLOCK_O=BLOCK_O,
        )
        return out
