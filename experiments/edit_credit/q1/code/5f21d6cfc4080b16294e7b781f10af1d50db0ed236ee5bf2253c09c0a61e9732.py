import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expand_prelu_kernel(W, WEXP, NPRELU: tl.constexpr, TILE: tl.constexpr):
    c = tl.program_id(0)
    base = c * TILE
    idx = base + tl.arange(0, TILE)
    w = tl.load(W + (idx % NPRELU))
    tl.store(WEXP + idx, w)


@triton.jit
def _prelu_tril_bias_kernel(X, WEXP, BIAS, OUT,
                            N, C, H, Wd,
                            TILE: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_n = pid_bc // C
    pid_c = pid_bc % C

    w0 = pid_w * TILE
    h0 = pid_h * TILE

    w_idx = w0 + tl.arange(0, TILE)
    h_idx = h0 + tl.arange(0, TILE)

    wmask = w_idx < Wd
    hmask = h_idx < H

    # X layout: [N, C, H, W]
    base = X + pid_n * (C * H * Wd) + pid_c * (H * Wd)
    offs = base + h_idx[:, None] * Wd + w_idx[None, :]
    mask = (hmask[:, None] & wmask[None, :])

    x = tl.load(offs, mask=mask, other=0.0)

    # PReLU: x * w[c]  (per-channel weight, pre-expanded)
    w = tl.load(WEXP + pid_c)
    y = x * w

    # tril over (H, W)
    keep = (h_idx[:, None] >= w_idx[None, :])
    y = tl.where(keep, y, 0.0)

    # add bias [C, 1, 1]
    b = tl.load(BIAS + pid_c)
    y = y + b

    o = OUT + pid_n * (C * H * Wd) + pid_c * (H * Wd)
    offs_o = o + h_idx[:, None] * Wd + w_idx[None, :]
    tl.store(offs_o, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.num_parameters = num_parameters
        self.in_channels = in_channels
        self.bias_shape = bias_shape
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        out = torch.empty_like(x)
        dev = x.device
        wexp = torch.empty((C,), dtype=x.dtype, device=dev)
        ETILE = 16
        _expand_prelu_kernel[(triton.cdiv(C, ETILE),)](
            self.prelu.weight, wexp,
            NPRELU=self.num_parameters, TILE=ETILE,
        )
        TILE = 16
        grid = (N * C, triton.cdiv(H, TILE), triton.cdiv(Wd, TILE))
        _prelu_tril_bias_kernel[grid](
            x, wexp, self.bias, out,
            N, C, H, Wd,
            TILE=TILE,
        )
        return out
