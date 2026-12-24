import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(
    x_ptr, out_ptr,
    C, L, Lout,
    K, S, P,
    BLOCK_L: tl.constexpr,
    KMAX: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_lo = tl.program_id(2)

    base = x_ptr + pid_b * C * L + pid_c * L
    out_base = out_ptr + pid_b * C * Lout + pid_c * Lout

    offs_lo = pid_lo * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_lo = offs_lo < Lout

    offs_k = tl.arange(0, KMAX)
    in_pos = offs_lo[None, :] * S - P + offs_k[:, None]
    mask = mask_lo[None, :] & (offs_k[:, None] < K) & (in_pos >= 0) & (in_pos < L)

    vals = tl.load(base + in_pos, mask=mask, other=0.0)
    vals = tl.where(vals > 0, 1.0, tl.where(vals < 0, -1.0, 0.0))
    s = tl.sum(vals, axis=0)
    s = s / K
    tl.store(out_base + offs_lo, s, mask=mask_lo)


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

        x = x.contiguous()
        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        KMAX = max(4, triton.next_power_of_2(K))
        grid = (C, B, triton.cdiv(Lout, BLOCK_L))
        _sign_avgpool1d_kernel[grid](
            x, out, C, L, Lout, K, S, P,
            BLOCK_L=BLOCK_L, KMAX=KMAX,
        )
        return out
