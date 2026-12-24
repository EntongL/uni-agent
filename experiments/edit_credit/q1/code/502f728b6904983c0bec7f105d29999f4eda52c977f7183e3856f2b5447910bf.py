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
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    if (pid_h >= Ho) or (pid_w >= Wo):
        return

    b = pid_b
    ho = pid_h
    wo = pid_w

    acc = tl.zeros((1,), dtype=X.dtype.element_ty)

    for c in range(C):
        for kh in range(Kh):
            r = ho * Sh + kh * Dh - Ph
            for kw in range(Kw):
                q = wo * Sw + kw * Dw - Pw
                # padded gather: 0 if out of the original [0,H)x[0,W) region
                inb = (r >= 0) & (r < H) & (q >= 0) & (q < W)
                rr = tl.where(inb, r, 0)
                qq = tl.where(inb, q, 0)
                # x[b, c, r, q]
                addr = ((b * C + c) * H + rr) * W + qq
                v = tl.load(X + addr)
                v = tl.where(inb, v, tl.zeros((), dtype=X.dtype.element_ty))
                acc = acc * v

    tl.store(OUT + b * L + ho * Wo + wo, acc)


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

    xc = x.contiguous()
    out = torch.empty((B, L), dtype=xc.dtype, device=xc.device)

    grid = (B, Ho, Wo)
    _unfold_prod_kernel[grid](
        xc, out,
        B, C, H, W,
        Kh, Kw,
        Dh, Dw,
        Ph, Pw,
        Sh, Sw,
        Ho, Wo,
        L,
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
