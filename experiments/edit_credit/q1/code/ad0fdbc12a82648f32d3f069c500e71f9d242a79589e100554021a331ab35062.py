import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_bias_kernel(
    x_ptr, w_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    B, L, P, K, Mout,
    Lp, Mp,
    Cw, Mw,
    Bb, Mb,
    Bo, Mo,
    C: tl.constexpr,
    M: tl.constexpr,
):
    # Mout = P - K + 1  (conv1d valid output length)
    pid = tl.program_id(0)
    b = pid // (M * Mout)
    rem = pid % (M * Mout)
    m = rem // Mout   # output channel
    p = rem % Mout    # spatial position

    # ---- adaptive avg pool 1d (input length L -> P) ----
    # PyTorch AdaptiveAvgPool1d boundaries:
    #   start = floor(t * L / P)
    #   end   = ceil((t+1) * L / P)
    # pooled[c, t] = mean over input indices [start, end)
    # conv out[m, p] = sum_{k=0..K-1} sum_c w[m,c,k] * pooled[c, p+k]
    # pooled[c, p+k] is nonzero only for t == p+k, so accumulate per channel.
    acc = tl.zeros((C,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        t = p + k
        start = (t * L) // P
        end = ((t + 1) * L + P - 1) // P   # ceil((t+1)*L/P)
        cnt = end - start
        s = tl.zeros((C,), dtype=x_ptr.dtype.element_ty)
        for i in range(start, end):
            s += tl.load(x_ptr + b * Lp + i * C + tl.arange(0, C))
        s = s / cnt
        w = tl.load(w_ptr + m * Cw + tl.arange(0, C) * Mw + k * Mw)
        acc += w * s

    # ---- conv1d over pooled length P -> Mout ----
    out = tl.sum(acc, axis=0)

    # reference: x = conv(x)  (adds conv.bias)  then  x = x + self.bias
    conv_bias = tl.load(conv_bias_ptr + m * Bb)
    bias = tl.load(bias_ptr + m * Bb)
    out = out + conv_bias + bias

    # out[b, m, p] is a single scalar
    tl.store(out_ptr + b * Bo + m * Mo + p, out)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, L = x.shape
        M = self.output_channels
        P = self.pool_length
        K = self.kernel_size
        Mout = P - K + 1

        out = torch.empty((B, M, Mout), device=x.device, dtype=x.dtype)

        grid = (B * M * Mout,)
        _pool_conv_bias_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            B, L, P, K, Mout,
            C * L, P * C,
            C * K, K,
            1, 1,
            M * Mout, Mout,
            C, M,
        )
        return out
