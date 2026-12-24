import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_expm1_leakyrelu_linear_kernel(
    x_ptr, w_ptr, lin_bias_ptr, self_bias_ptr, out_ptr,
    batch_size, in_features, out_features,
    negative_slope,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_k = tl.program_id(1)

    i_offsets = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # Accumulator for the dot product
    acc = tl.zeros((BLOCK_I, BLOCK_K), dtype=x_ptr.dtype.element_ty)

    for j_start in range(0, in_features, BLOCK_J):
        j_offsets = j_start + tl.arange(0, BLOCK_J)
        j_mask = j_offsets < in_features

        # Load x tile: (BLOCK_I, BLOCK_J)
        x_mask = (i_offsets[:, None] < batch_size) & (j_mask[None, :])
        x_tile = tl.load(x_ptr + i_offsets[:, None] * in_features + j_offsets[None, :], mask=x_mask, other=0.0)

        # expm1: exp(x) - 1
        x_act = tl.exp(x_tile) - 1.0

        # leaky_relu
        x_act = tl.where(x_act < 0, x_act * negative_slope, x_act)

        # Load weight tile: weight is (out_features, in_features), we need w[k, j]
        # w_ptr + k_offsets * in_features + j_offsets
        w_mask = (k_offsets[:, None] < out_features) & (j_mask[None, :])
        w_tile = tl.load(w_ptr + k_offsets[:, None] * in_features + j_offsets[None, :], mask=w_mask, other=0.0)

        # acc += x_act @ w_tile^T  -> (BLOCK_I, BLOCK_J) @ (BLOCK_K, BLOCK_J)^T
        # We need sum over j: x_act[i, j] * w_tile[k, j]
        # So we do: acc += dot(x_act, trans(w_tile))
        acc += tl.dot(x_act, tl.trans(w_tile))

    # Add biases
    kb_mask = k_offsets < out_features
    lin_bias = tl.load(lin_bias_ptr + k_offsets, mask=kb_mask, other=0.0)
    self_bias = tl.load(self_bias_ptr + k_offsets, mask=kb_mask, other=0.0)

    acc += (lin_bias + self_bias)[None, :]

    # Store output
    out_mask = (i_offsets[:, None] < batch_size) & (k_offsets[None, :] < out_features)
    out_ptr_offset = i_offsets[:, None] * out_features + k_offsets[None, :]
    tl.store(out_ptr + out_ptr_offset, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features
        self.negative_slope = negative_slope

    def forward(self, x):
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features

        out = torch.empty((batch_size, out_features), device=x.device, dtype=x.dtype)

        BLOCK_I = 16
        BLOCK_K = 16
        BLOCK_J = 32

        grid = (triton.cdiv(batch_size, BLOCK_I), triton.cdiv(out_features, BLOCK_K))
        _fused_expm1_leakyrelu_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            batch_size, in_features, out_features,
            self.negative_slope,
            BLOCK_I=BLOCK_I,
            BLOCK_K=BLOCK_K,
            BLOCK_J=BLOCK_J,
        )
        return out
