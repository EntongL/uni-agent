import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_pool_conv_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    N: tl.constexpr,  # input_channels = 3
    M: tl.constexpr,  # output_channels = 16
    K: tl.constexpr,  # kernel_size = 3
    P: tl.constexpr,  # pool_length = 5
    S: tl.constexpr,  # sequence_length = 32
    B: tl.constexpr,  # batch_size = 128
):
    # Grid: (B, M) - one program per (batch, output_channel)
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # Compute pooled values: P values, each is average of N channels over a slice
    # pooled[p, ic] for p in [0,P), ic in [0,N)
    # We'll compute the conv output directly:
    # out[b, oc, i] = sum_ic sum_k weight[oc, ic, k] * pooled[i+k, ic] + conv_bias[oc] + extra_bias[oc]
    # out_len = P - K + 1 = 3

    out_len = P - K + 1  # = 3

    for i in range(out_len):
        total = tl.zeros((N,), dtype=tl.float32)
        for k in range(K):
            p = i + k
            # Compute pooled[p, ic] for all ic
            # start = p * S // P, end = (p+1) * S // P
            start = p * S // P
            end = (p + 1) * S // P
            length = end - start
            # Load x[b, ic, start:end] and average
            # x layout: (B, N, S) so x[b, ic, s] is at x_ptr + b*N*S + ic*S + s
            s_off = tl.arange(0, 32)
            s_mask = s_off < length
            ic_off = tl.arange(0, N)
            # Load (N, 32) block
            vals = tl.load(
                x_ptr + b * N * S + ic_off[:, None] * S + (start + s_off)[None, :],
                mask=s_mask[None, :],
                other=0.0,
            )
            pooled_ic = tl.sum(vals, axis=1) / length
            # Load weight[oc, ic, k]
            w = tl.load(weight_ptr + oc * N * K + ic_off * K + k)
            total += pooled_ic * w
        result = tl.sum(total)
        cb = tl.load(conv_bias_ptr + oc)
        eb = tl.load(extra_bias_ptr + oc)
        tl.store(out_ptr + b * M * out_len + oc * out_len + i, result + cb + eb)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length

    def forward(self, x):
        batch_size = x.shape[0]
        input_channels = self.input_channels
        output_channels = self.output_channels
        sequence_length = x.shape[2]
        pool_length = self.pool_length
        kernel_size = self.kernel_size
        out_len = pool_length - kernel_size + 1

        out = torch.empty((batch_size, output_channels, out_len),
                          device=x.device, dtype=x.dtype)

        grid = (batch_size, output_channels)
        _fused_pool_conv_bias_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            N=input_channels,
            M=output_channels,
            K=kernel_size,
            P=pool_length,
            S=sequence_length,
            B=batch_size,
        )
        return out
