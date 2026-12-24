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
    BLOCK_L: tl.constexpr,      # output positions per program
    BLOCK_K: tl.constexpr,      # kernel window padded to power of two
):
    # axis0: b * C + c ; axis1: tile of l_out positions
    bc = tl.program_id(0)
    tile = tl.program_id(1)
    c = bc % C
    b = bc // C

    offs_l = tile * BLOCK_L + tl.arange(0, BLOCK_L)   # [BLOCK_L] output positions
    mask_l = offs_l < Lout

    base = b * (C * L) + c * L
    # candidate input position in sequence: j[l, i] = stride*l + i*dil - pad
    offs_i = tl.arange(0, BLOCK_K)
    j = stride * offs_l[:, None] - pad + offs_i[None, :] * dil   # [BLOCK_L, BLOCK_K]
    mask = (offs_i[None, :] < K) & (j >= 0) & (j < L)            # [BLOCK_L, BLOCK_K]
    mask = mask & mask_l[:, None]

    # Ignore out-of-window (padded) candidates via -inf; the sqrt is computed on the
    # actual input element exactly like torch.sqrt(x), then maxed over the window.
    # Never produces NaN (input non-negative, out-of-window masked with -inf).
    vals = tl.load(x_ptr + base + j, mask=mask, other=float("-inf"))
    sqrt_vals = tl.sqrt(vals)
    m = tl.max(sqrt_vals, 1)   # [BLOCK_L]

    out_base = b * (C * Lout) + c * Lout
    tl.store(out_ptr + out_base + offs_l, m, mask=mask_l)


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
        BLOCK_K = max(triton.next_power_of_2(K), 1)
        bc = B * C
        # keep total programs (bc * tiles) <= 65535 via sequence tiling
        BLOCK_L = 32
        tiles = triton.cdiv(Lout, BLOCK_L)
        if bc * tiles > 65535:
            BLOCK_L = 64
            tiles = triton.cdiv(Lout, BLOCK_L)
        _sqrt_maxpool1d_kernel[(bc, tiles)](
            x, out, C, L, K, stride, pad, dil, Lout,
            BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K,
        )
        return out
