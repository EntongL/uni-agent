import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    X,  # pointer to input (B, C, H, W) contiguous
    OUT,  # pointer to output (B, L)
    B, C, H, W,
    Kh, Kw,  # kernel sizes
    Dh, Dw,  # dilations
    Ph, Pw,  # paddings
    Sh, Sw,  # strides
    Ho, Wo,  # output spatial dims
    L,  # Ho * Wo
    TOTAL,  # B * L
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    dt = X.dtype.element_ty

    offs = tl.arange(0, BLOCK_P)
    # iterate tiles of BLOCK_P pixels; total programs = npg
    for base in range(pid * BLOCK_P, TOTAL, npg * BLOCK_P):
        flat = base + offs
        mask_p = flat < TOTAL

        b = flat // L
        rem = flat - b * L
        ho = rem // Wo
        wo = rem - ho * Wo

        acc = tl.full((BLOCK_P,), 1, dtype=dt)

        for c in range(C):
            for kh in range(Kh):
                r = ho * Sh + kh * Dh - Ph
                for kw in range(Kw):
                    q = wo * Sw + kw * Dw - Pw
                    inb = (r >= 0) & (r < H) & (q >= 0) & (q < W) & mask_p
                    rr = tl.where(inb, r, 0)
                    qq = tl.where(inb, q, 0)
                    addr = ((b * C + c) * H + rr) * W + qq
                    v = tl.load(X + addr, mask=mask_p, other=0)
                    v = tl.where(inb, v, 0)
                    acc = acc * v

        tl.store(OUT + flat, acc, mask=mask_p)


def _unfold_prod(x, kernel_size, dilation, padding, stride):
    B, C, H, W = x.shape
    Kh, Kw = int(kernel_size[0]), int(kernel_size[1])
    Dh, Dw = int(dilation[0]), int(dilation[1])
    Ph, Pw = int(padding[0]), int(padding[1])
    Sh, Sw = int(stride[0]), int(stride[1])
    Kdh = (Kh - 1) * Dh + 1
    Kdw = (Kw - 1) * Dw + 1
    Ho = (H + 2 * Ph - Kdh) // Sh + 1
    Wo = (W + 2 * Pw - Kdw) // Sw + 1
    L = Ho * Wo
    TOTAL = B * L

    xc = x.contiguous()
    out = torch.empty((B, L), dtype=xc.dtype, device=xc.device)

    BLOCK_P = 128
    # fixed grid, well under the 65535 coreDim limit
    NUM_PROG = 4096
    _unfold_prod_kernel[(NUM_PROG,)](
        xc, out,
        B, C, H, W,
        Kh, Kw,
        Dh, Dw,
        Ph, Pw,
        Sh, Sw,
        Ho, Wo,
        L,
        TOTAL,
        BLOCK_P=BLOCK_P,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(int(v) for v in kernel_size)
        self.dilation = tuple(int(v) for v in dilation)
        self.padding = tuple(int(v) for v in padding)
        self.stride = tuple(int(v) for v in stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _unfold_prod(x, self.kernel_size, self.dilation, self.padding, self.stride)
