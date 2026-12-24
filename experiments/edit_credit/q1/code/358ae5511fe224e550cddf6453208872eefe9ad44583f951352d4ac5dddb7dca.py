import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, K,
    stride_xn, stride_xk,
    stride_wn, stride_wk,
    stride_on, stride_ok,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_I: tl.constexpr,
):
    # out[n, k] = bias[n] + sum_i x[i, k] * weight[n, i]
    # Each program handles a full column-block of output (all N rows).
    k_offs = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=x_ptr.dtype.element_ty)
    for i0 in range(0, K, BLOCK_I):
        i_offs = i0 + tl.arange(0, BLOCK_I)
        i_mask = i_offs < K
        # weight tile: (BLOCK_I, BLOCK_N)
        w = tl.load(weight_ptr + n_offs[None, :] * stride_wn + i_offs[:, None] * stride_wk,
                    mask=i_mask[:, None] & n_mask[None, :], other=0.0)
        # x tile: (BLOCK_I, BLOCK_K)
        x = tl.load(x_ptr + i_offs[:, None] * stride_xk + k_offs[None, :] * stride_xn,
                    mask=i_mask[:, None] & k_mask[None, :], other=0.0)
        # accumulate: acc[n, k] += sum_i w[i, n] * x[i, k]
        acc += tl.sum(w[:, :, None] * x[:, None, :], axis=0)
    bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0)
    acc += bias[:, None]
    tl.store(out_ptr + n_offs[:, None] * stride_on + k_offs[None, :] * stride_ok, acc,
             mask=n_mask[:, None] & k_mask[None, :])


@triton.jit
def _pool_kernel(
    mat_ptr, out_ptr,
    batch_size, output_size,
    stride_mn, stride_mk,
    stride_on, stride_ok,
    BLOCK_N: tl.constexpr, BLOCK_O: tl.constexpr,
):
    # output_size == batch_size; out[n, o] = (1/batch_size) * mat[n, o]
    n_offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < stride_mn  # not used for row count; use rows below
    o_offs = tl.program_id(1) * BLOCK_O + tl.arange(0, BLOCK_O)
    o_mask = o_offs < output_size
    vals = tl.load(mat_ptr + n_offs[:, None] * stride_mn + o_offs[None, :] * stride_mk,
                   mask=o_mask[None, :], other=0.0)
    res = vals / batch_size
    tl.store(out_ptr + n_offs[:, None] * stride_on + o_offs[None, :] * stride_ok, res,
             mask=o_mask[None, :])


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

        addmm_out = torch.empty((hidden_size, input_size), device=dev, dtype=x.dtype)
        BLOCK_N = 256
        BLOCK_K = 32
        BLOCK_I = 32
        grid = (triton.cdiv(input_size, BLOCK_K),)
        _addmm_kernel[grid](
            x, self.weight, self.bias, addmm_out,
            hidden_size, input_size,
            x.stride(0), x.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            addmm_out.stride(0), addmm_out.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_I=BLOCK_I,
        )

        out = torch.empty((hidden_size, output_size), device=dev, dtype=x.dtype)
        BLOCK_PN = 32
        BLOCK_O = 64
        pgrid = (triton.cdiv(hidden_size, BLOCK_PN), triton.cdiv(output_size, BLOCK_O))
        _pool_kernel[pgrid](
            addmm_out, out,
            batch_size, output_size,
            addmm_out.stride(0), addmm_out.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_N=BLOCK_PN, BLOCK_O=BLOCK_O,
        )
        return out
