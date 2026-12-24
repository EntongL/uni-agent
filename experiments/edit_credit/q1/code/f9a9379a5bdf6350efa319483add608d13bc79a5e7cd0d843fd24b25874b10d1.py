import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, out_ptr,
    C: tl.constexpr, O: tl.constexpr, L, out_len,
    W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # out[n, o, l] = sum_{k,c} w[o, k, c] * x[n, c, l + k]
    # x: [N, C, L]; w: [O, K, C]; out: [N, O, out_len]
    # Kahan compensated summation to reduce fp32 accumulation error.
    n = tl.program_id(0)
    o = tl.program_id(1)
    l0 = tl.program_id(2) * BLOCK_L

    if l0 >= out_len:
        return

    for li in range(l0, min(l0 + BLOCK_L, out_len)):
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        comp = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for k in tl.static_range(W):
            for cb in tl.static_range(0, C, BLOCK_C):
                cs = cb + tl.arange(0, BLOCK_C)
                xoff = n * C * L + cs * L + (li + k)
                xv = tl.load(x_ptr + xoff, mask=cs < C, other=0.0)
                woff = o * W * C + k * C + cs
                wv = tl.load(w_ptr + woff, mask=cs < C, other=0.0)
                term = xv * wv
                y = term - comp
                t = acc + y
                comp = (t - acc) - y
                acc = t
        tl.store(out_ptr + n * O * out_len + o * out_len + li, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight  # [O, C, K]
        conv_bias = self.conv.bias  # [O]
        N, C, L = x.shape
        out_len = L - self.kernel_size + 1
        out = torch.empty((N, self.out_channels, out_len),
                          device=x.device, dtype=x.dtype)
        w = weight.permute(0, 2, 1).contiguous()  # [O, K, C]
        BLOCK_C = 16
        BLOCK_L = 8
        grid = (N, self.out_channels, (out_len + BLOCK_L - 1) // BLOCK_L)
        _conv1d_kernel[grid](
            x, w, out,
            C, self.out_channels, L, out_len,
            W=self.kernel_size,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
            num_warps=4,
        )
        out = out + conv_bias.view(1, self.out_channels, 1) + self.bias
        return out
