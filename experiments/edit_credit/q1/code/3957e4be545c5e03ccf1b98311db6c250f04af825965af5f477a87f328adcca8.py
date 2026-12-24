import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    C,
    L,
    Lout,
    K,
    S,
    P,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * Lout)
    rem = pid % (C * Lout)
    c = rem // Lout
    o = rem % Lout

    base = x_ptr + (b * C + c) * L
    out_base = out_ptr + (b * C + c) * Lout

    offs = tl.arange(0, BLOCK_L)
    start = o * S - P
    idx = start + offs
    mask = (idx >= 0) & (idx < L)
    x = tl.load(base + idx, mask=mask, other=0.0)
    x = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    s = tl.sum(x, axis=0) / K
    tl.store(out_base + o, s)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Lout = (L + 2 * P - K) // S + 1
        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)
        grid = (B * C * Lout,)
        _sign_avgpool1d_kernel[grid](
            x, out, C, L, Lout, K, S, P, BLOCK_L=K
        )
        return out
