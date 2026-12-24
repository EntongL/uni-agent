import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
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
    m = rem // Mout
    p = rem % Mout

    # ---- adaptive avg pool 1d (input length L -> P) ----
    # pooled[c, t] = mean over input indices [t*L//P, (t+1)*L//P)
    # conv out[m] = sum_{k=0..K-1} sum_c w[m,c,k] * pooled[c, m+k]
    # pooled[c, m+k] is nonzero only for t == m+k, so accumulate those.
    acc = tl.zeros((C,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        t = m + k
        start = (t * L) // P
        end = ((t + 1) * L) // P
        cnt = end - start
        s = tl.zeros((C,), dtype=x_ptr.dtype.element_ty)
        for i in range(start, end):
            s += tl.load(x_ptr + b * Lp + i * C + tl.arange(0, C))
        acc += s / cnt

    # ---- conv1d over pooled length P -> Mout ----
    out = tl.zeros((M,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        w = tl.load(w_ptr + m * Cw + tl.arange(0, C) * Mw + k * Mw)
        out += tl.sum(w * acc, axis=0)

    bias = tl.load(bias_ptr + m * Bb + tl.arange(0, Mb))
    out = out + bias

    tl.store(out_ptr + b * Bo + m * Mo + tl.arange(0, M), out)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.weight = nn.Parameter(
            torch.randn(output_channels, input_channels, kernel_size) * (1.0 / (input_channels * kernel_size))
        )

    def forward(self, x):
        B, C, L = x.shape
        M = self.output_channels
        P = self.pool_length
        K = self.kernel_size
        Mout = P - K + 1

        out = torch.empty((B, M, Mout), device=x.device, dtype=x.dtype)

        grid = (B * M * Mout,)
        _pool_conv_bias_kernel[grid](
            x, self.weight, self.bias, out,
            B, L, P, K, Mout,
            C * L, P * C,
            C * K, K,
            1, 1,
            M * Mout, Mout,
            C, M,
        )
        return out
