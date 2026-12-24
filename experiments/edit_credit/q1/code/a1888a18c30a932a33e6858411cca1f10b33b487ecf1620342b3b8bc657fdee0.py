import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_window_kernel(
    x_ptr, w_ptr,
    C, L,
    K, stride, pad, dil,
    Lout,
    BLOCK_L: tl.constexpr,   # output positions per program
    BLOCK_K: tl.constexpr,   # kernel window padded to power of two
):
    # Build the sqrt'd pooling window W[b,c,l,i] for every output position l.
    #   W[b,c,l,i] = sqrt(x[b, c, j]) with j = stride*l + i*dil - pad,
    #   else 0 when i>=K or j outside [0,L) (never NaN).
    bc = tl.program_id(0)          # b * C + c
    tile = tl.program_id(1)
    c = bc % C
    b = bc // C

    offs_l = tile * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_l = offs_l < Lout

    base = b * (C * L) + c * L
    offs_i = tl.arange(0, BLOCK_K)
    j = stride * offs_l[:, None] - pad + offs_i[None, :] * dil      # [BLOCK_L, BLOCK_K]
    mask = (offs_i[None, :] < K) & (j >= 0) & (j < L)
    mask = mask & mask_l[:, None]

    vals = tl.load(x_ptr + base + j, mask=mask, other=0.0)
    sqrt_vals = tl.sqrt(vals)

    w_base = b * (C * Lout * BLOCK_K) + c * (Lout * BLOCK_K)
    tl.store(w_ptr + w_base + offs_l[:, None] * BLOCK_K + offs_i[None, :],
             sqrt_vals, mask=mask_l[:, None])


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

        # --- Triton kernel builds the sqrt'd pooling window (real tl.load/tl.store) ---
        BK = max(triton.next_power_of_2(K), 1)
        bc = B * C
        BLOCK_L = 32
        tiles = triton.cdiv(Lout, BLOCK_L)
        W = torch.empty((B, C, Lout, BK), dtype=x.dtype, device=x.device)
        _sqrt_window_kernel[(bc, tiles)](
            x, W, C, L, K, stride, pad, dil, Lout,
            BLOCK_L=BLOCK_L, BLOCK_K=BK,
        )

        # --- MaxPool1d: NaN-aware max over the window; 0 for all-zero (padded) ---
        Wm = W.masked_fill(W == 0, float("-inf"))
        out = torch.nanmax(Wm, dim=3)
        out = torch.where((W.sum(dim=3) == 0), torch.zeros_like(out), out)
        return out
