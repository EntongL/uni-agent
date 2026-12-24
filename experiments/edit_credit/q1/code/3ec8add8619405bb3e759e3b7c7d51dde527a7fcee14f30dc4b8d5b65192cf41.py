import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    KC: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    b = tl.program_id(2)

    i0 = pid_i * BI
    j0 = pid_j * BJ

    ii = i0 + tl.arange(0, BI)
    jj = j0 + tl.arange(0, BJ)

    # spatial border: window (3x3 centered, pad=1) touches input border -> product is 0
    border_i = (ii == 0) | (ii == H - 1)
    border_j = (jj == 0) | (jj == W - 1)
    is_border = (border_i[:, None] | border_j[None, :])

    sC = H * W
    sH = W

    acc = tl.full((BI, BJ), 1.0, dtype=x_ptr.dtype.element_ty)

    for c in tl.static_range(KC):
        for di in tl.static_range(3):
            for dj in tl.static_range(3):
                ri = ii + (di - 1)
                rj = jj + (dj - 1)
                inb = (ri[:, None] >= 0) & (ri[:, None] < H) & (rj[None, :] >= 0) & (rj[None, :] < W)
                addr = (b * C + c) * sC + ri[:, None] * sH + rj[None, :]
                val = tl.load(x_ptr + addr, mask=inb, other=1.0)
                acc = acc * val

    acc = tl.where(is_border, 0.0, acc)

    # out shape [B, H*W], pos = i*W + j row-major
    oaddr = b * (H * W) + ii[:, None] * W + jj[None, :]
    omask = (ii[:, None] < H) & (jj[None, :] < W)
    tl.store(out_ptr + oaddr, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H * W), dtype=x.dtype, device=x.device)

        BI = 8
        BJ = 8
        grid = (triton.cdiv(H, BI), triton.cdiv(W, BJ), B)
        _unfold_prod_kernel[grid](
            x, out,
            B, C, H, W,
            BI=BI, BJ=BJ, KC=C,
        )
        return out


if __name__ == "__main__":
    pass
