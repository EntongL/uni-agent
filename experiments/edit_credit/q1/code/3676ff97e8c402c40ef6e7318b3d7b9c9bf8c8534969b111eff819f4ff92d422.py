import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, L, P, K,
    Lp, Mp,
    Cw, Mw,
    Bb, Mb,
    Bo, Mo,
    C: tl.constexpr,
    M: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (M * P)
    rem = pid % (M * P)
    m = rem // P
    p = rem % P

    # ---- adaptive avg pool 1d (input length L -> P) ----
    # output p covers input indices [p*L//P, (p+1)*L//P)
    start = (p * L) // P
    end = ((p + 1) * L) // P
    cnt = end - start

    acc = tl.zeros((C,), dtype=x_ptr.dtype.element_ty)
    for i in range(start, end):
        acc += tl.load(x_ptr + b * Lp + i * C + tl.arange(0, C))
    acc = acc / cnt

    # ---- conv1d (valid, kernel K) over pooled length P -> M ----
    # out[m] = sum_{k=0..K-1} sum_{c=0..C-1} w[m, c, k] * pooled[c, m + k]
    # pooled[c, t] = acc[c] if t == p else 0
    # so only k = p - m contributes (when 0 <= p-m < K)
    k = p - m
    valid = (k >= 0) & (k < K)
    w = tl.load(w_ptr + m * Cw + tl.arange(0, C) * Mw + k * Mw)
    out = tl.where(valid, tl.sum(w * acc, axis=0), 0.0)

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

        out = torch.empty((B, M, P), device=x.device, dtype=x.dtype)

        grid = (B * M * P,)
        _pool_conv_bias_kernel[grid](
            x, self.weight, self.bias, out,
            B, L, P, K,
            C * L, P * C,
            C * K, K,
            1, 1,
            M * P, P,
            C, M,
        )
        return out
