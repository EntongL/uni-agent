import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    C, L,
    K, stride, pad, dil,
    Lout,
    BLOCK_L: tl.constexpr,
):
    # axis0: b * C + c ; axis1: l_out
    bc = tl.program_id(0)
    l_out = tl.program_id(1)
    c = bc % C
    b = bc // C

    # candidate input position in sequence: j = stride*l_out + i*dil - pad, i in [0, K)
    base = b * (C * L) + c * L
    j = stride * l_out - pad

    offs_i = tl.arange(0, BLOCK_L)
    mask_i = offs_i < K
    j_idx = j + offs_i * dil
    mask = mask_i & (j_idx >= 0) & (j_idx < L)

    vals = tl.load(x_ptr + base + j_idx, mask=mask, other=float("-inf"))
    sqrt_vals = tl.sqrt(vals)
    m = tl.max(sqrt_vals, 0)

    out_base = b * (C * Lout) + c * Lout
    tl.store(out_ptr + out_base + l_out, m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        stride = self.stride
        pad = self.padding
        dil = self.dilation
        Lout = (L + 2 * pad - dil * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C, Lout), dtype=x.dtype, device=x.device)
        BLOCK_L = max(triton.next_power_of_2(K), 1)
        grid = (B * C, Lout)
        _sqrt_maxpool1d_kernel[grid](
            x, out, C, L, K, stride, pad, dil, Lout, BLOCK_L=BLOCK_L,
        )
        return out
