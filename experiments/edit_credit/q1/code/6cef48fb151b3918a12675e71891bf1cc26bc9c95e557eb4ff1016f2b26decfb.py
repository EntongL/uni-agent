import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    C, H, W, L,
    C3: tl.constexpr,
    BLK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)
    l0 = pid_t * BLK
    base = x_ptr + pid_n * (C * H * W)
    obase = out_ptr + pid_n * L

    c_off = tl.arange(0, C3)
    s_off = tl.arange(0, 9)
    a3 = tl.arange(0, 3)
    N: tl.constexpr = C3 * 9
    coff = c_off[:, None] * (H * W) + s_off[None, :]  # (C3,9)

    l = l0 + tl.arange(0, BLK)
    lmask = l < L
    wL = l % W
    hL = l // W
    rp = (hL[:, None] - 1 + a3[None, :]) * W   # (BLK,3)
    cp_ = (wL[:, None] - 1 + a3[None, :])        # (BLK,3)
    spat3 = rp[:, :, None] + cp_[:, None, :]     # (BLK,3,3)
    spat = tl.reshape(spat3, (BLK, 9))          # (BLK,9)
    offs = spat[:, None, :] + coff[None, :, :]  # (BLK,C3,9)
    mask = (c_off[None, :, None] < C) & lmask[:, None, None]
    vals = tl.load(base + offs, mask=mask, other=1.0)
    vals2 = tl.reshape(vals, (BLK, N))
    cpd = tl.cumprod(vals2, 1)                   # (BLK,N)
    j = tl.arange(0, N)
    last = tl.where(j[None, :] == (N - 1), cpd, 0.0)
    prod = tl.sum(last, 1)                       # (BLK,)
    tl.store(obase + l, prod, mask=lmask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)
        self.unfold = nn.Unfold(kernel_size=kernel_size, dilation=dilation,
                                padding=padding, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        Hl = (H + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
        Wl = (W + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1
        L = Hl * Wl
        out = torch.empty((B, L), device=x.device, dtype=x.dtype)

        if self.kernel_size == (3, 3) and self.dilation == (1, 1) \
                and self.padding == (1, 1) and self.stride == (1, 1) \
                and C <= 128:
            C3 = _next_pow2(C)
            BLK = 32
            ntiles = (L + BLK - 1) // BLK
            grid = (B, ntiles)
            _unfold_prod_kernel[grid](x, out, C, H, W, L, C3=C3, BLK=BLK)
            return out
        else:
            u = self.unfold(x)
            return torch.prod(u, dim=1)
