import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # Each program computes a BLOCK_OUT x BLOCK_OUT tile of the output.
    # out = (logical_or(x>0, x<1)).float() @ W.T + bias
    pid = tl.program_id(0)
    out_tiles = out_features // BLOCK_OUT
    out_tile = pid // out_tiles
    in_tile = pid % out_tiles

    out_off = out_tile * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    # W is (out_features, in_features); we need W[out, in]
    # Compute sum over in_features in BLOCK_IN chunks
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for in_start in range(0, in_features, BLOCK_IN):
        in_off = in_start + tl.arange(0, BLOCK_IN)
        in_mask = in_off < in_features
        # x is (batch_size, in_features); sum over batch for each in
        # Actually we need: for each out, sum_in x_eff[batch, in] * W[out, in]
        # x_eff[batch, in] = logical_or(x[batch,in]>0, x[batch,in]<1)
        # Let's compute x_eff as (batch_size, BLOCK_IN) then multiply
        # Load x tile: (batch_size, BLOCK_IN)
        x_tile = tl.load(x_ptr + tl.arange(0, batch_size) * in_features + in_off,
                         mask=in_mask[None, :], other=0.0)
        x_eff = tl.where((x_tile > 0) | (x_tile < 1), 1.0, 0.0)
        # W tile: (BLOCK_OUT, BLOCK_IN)
        w_tile = tl.load(w_ptr + out_off[:, None] * in_features + in_off[None, :],
                         mask=in_mask[None, :], other=0.0)
        # acc[out] += sum_batch x_eff[batch, in] * w_tile[out, in]
        # = sum_in (sum_batch x_eff[batch,in]) * w_tile[out,in]
        # Actually: acc[out] = sum_in sum_batch x_eff[b,in] * W[out,in]
        # = sum_in W[out,in] * (sum_b x_eff[b,in])
        x_sum = tl.sum(x_eff, axis=0)  # (BLOCK_IN,)
        acc += tl.sum(w_tile * x_sum[None, :], axis=1)

    # Add bias
    bias = tl.load(b_ptr + out_off)
    result = acc + bias
    tl.store(out_ptr + out_off, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((self.out_features,), device=x.device, dtype=torch.float32)
        # W is (out_features, in_features), bias is (out_features,)
        # We need to handle batch dimension: sum over batch
        # Actually the reference does: x = logical_or(...), then linear(x.float())
        # linear does x @ W.T + linear.bias, so output is (batch_size, out_features)
        # Then adds self.bias (out_features,)
        # So output is (batch_size, out_features)
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=torch.float32)

        BLOCK_OUT = 64
        BLOCK_IN = 128
        # Grid: for each batch element, compute out_features outputs
        # Let's do one program per (batch, out_tile)
        batch_size = x.shape[0]
        out_tiles = self.out_features // BLOCK_OUT
        grid = (batch_size * out_tiles,)

        _logical_or_linear_kernel_batch[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out


@triton.jit
def _logical_or_linear_kernel_batch(
    x_ptr, w_ptr, lin_bias_ptr, extra_bias_ptr, out_ptr,
    in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    out_tiles = out_features // BLOCK_OUT
    batch_idx = pid // out_tiles
    out_tile = pid % out_tiles

    out_off = out_tile * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for in_start in range(0, in_features, BLOCK_IN):
        in_off = in_start + tl.arange(0, BLOCK_IN)
        in_mask = in_off < in_features
        x_val = tl.load(x_ptr + batch_idx * in_features + in_off,
                        mask=in_mask, other=0.0)
        x_eff = tl.where((x_val > 0) | (x_val < 1), 1.0, 0.0)
        w_tile = tl.load(w_ptr + out_off[:, None] * in_features + in_off[None, :],
                         mask=in_mask[None, :], other=0.0)
        acc += tl.sum(w_tile * x_eff[None, :], axis=1)

    lin_bias = tl.load(lin_bias_ptr + out_off)
    extra_bias = tl.load(extra_bias_ptr + out_off)
    result = acc + lin_bias + extra_bias
    tl.store(out_ptr + batch_idx * out_features + out_off, result)
