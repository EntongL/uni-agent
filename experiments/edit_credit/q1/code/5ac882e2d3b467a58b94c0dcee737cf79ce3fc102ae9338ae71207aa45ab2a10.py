import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(
    x_ptr, pooled_ptr,
    S: tl.constexpr,  # sequence_length = 32
    P: tl.constexpr,  # pool_length = 5
    IC: tl.constexpr,  # input_channels = 3
):
    # Grid: (batch, P) - one program per (batch, pool_output_index)
    b = tl.program_id(0)
    p = tl.program_id(1)

    start = p * S // P
    end = (p + 1) * S // P
    length = end - start

    # Load x[b, :, start:end] -> shape (IC, length)
    # x layout: (B, IC, S), so x[b, ic, s] = x_ptr[b*IC*S + ic*S + s]
    s_off = tl.arange(0, S)
    s_mask = (s_off >= start) & (s_off < end)
    ic_off = tl.arange(0, IC)

    vals = tl.load(
        x_ptr + b * IC * S + ic_off[:, None] * S + s_off[None, :],
        mask=s_mask[None, :],
        other=0.0,
    )
    # Average along sequence dimension
    result = tl.sum(vals, axis=1) / length

    # Store to pooled[b, ic, p]
    # pooled layout: (B, IC, P), so pooled[b, ic, p] = pooled_ptr[b*IC*P + ic*P + p]
    tl.store(
        pooled_ptr + b * IC * P + ic_off * P + p,
        result,
    )


@triton.jit
def _conv_bias_kernel(
    pooled_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    IC: tl.constexpr,  # input_channels = 3
    OC: tl.constexpr,  # output_channels = 16
    K: tl.constexpr,   # kernel_size = 3
    P: tl.constexpr,   # pool_length = 5
):
    # Grid: (batch, OC) - one program per (batch, output_channel)
    b = tl.program_id(0)
    oc = tl.program_id(1)

    out_len = P - K + 1  # = 3

    for i in range(out_len):
        # out[b, oc, i] = sum_ic sum_k weight[oc, ic, k] * pooled[b, ic, i+k]
        #                + conv_bias[oc] + extra_bias[oc]
        total = 0.0
        for k in range(K):
            p_idx = i + k
            # Load pooled[b, :, p_idx] -> shape (IC,)
            ic_off = tl.arange(0, IC)
            pooled_vals = tl.load(
                pooled_ptr + b * IC * P + ic_off * P + p_idx,
            )
            # Load weight[oc, :, k] -> shape (IC,)
            # weight layout: (OC, IC, K), so weight[oc, ic, k] = weight_ptr[oc*IC*K + ic*K + k]
            w = tl.load(
                weight_ptr + oc * IC * K + ic_off * K + k,
            )
            total += tl.sum(pooled_vals * w)

        cb = tl.load(conv_bias_ptr + oc)
        eb = tl.load(extra_bias_ptr + oc)
        # out layout: (B, OC, out_len), so out[b, oc, i] = out_ptr[b*OC*out_len + oc*out_len + i]
        tl.store(
            out_ptr + b * OC * out_len + oc * out_len + i,
            total + cb + eb,
        )


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.pool_length = pool_length
        self.kernel_size = kernel_size
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        IC = x.shape[1]       # input_channels = 3
        OC = self.conv.weight.shape[0]  # output_channels = 16
        S = x.shape[2]        # sequence_length = 32
        P = self.pool_length  # pool_length = 5
        K = self.kernel_size  # kernel_size = 3
        out_len = P - K + 1

        pooled = torch.empty((batch_size, IC, P), device=x.device, dtype=x.dtype)
        out = torch.empty((batch_size, OC, out_len), device=x.device, dtype=x.dtype)

        grid_pool = (batch_size, P)
        _pool_kernel[grid_pool](
            x, pooled,
            S=S, P=P, IC=IC,
        )

        grid_conv = (batch_size, OC)
        _conv_bias_kernel[grid_conv](
            pooled, self.conv.weight, self.conv.bias, self.bias, out,
            IC=IC, OC=OC, K=K, P=P,
        )
        return out
