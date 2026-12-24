import torch
import triton
import triton.language as tl


@triton.jit
def _knn_dim1_kernel(x_ptr, o_ptr,
                     B, C, H, W,
                     CBLK: tl.constexpr, HBLK: tl.constexpr, WBLK: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    ncb = CBLK // 16
    pid_b = pid_bc // ncb
    pid_c = pid_bc % ncb

    offs_c = pid_c * CBLK + tl.arange(0, CBLK)
    offs_h = pid_h * HBLK + tl.arange(0, HBLK)
    offs_w = pid_w * WBLK + tl.arange(0, WBLK)

    mask_c = offs_c < C
    mask_h = offs_h < H
    mask_w = offs_w < W

    base = pid_b * (C * H * W)
    stride_c = H * W
    stride_h = W

    c3 = offs_c[:, None, None]
    h3 = offs_h[None, :, None]
    w3 = offs_w[None, None, :]
    off3 = base + c3 * stride_c + h3 * stride_h + w3
    omask_o = mask_c[:, None, None] & mask_h[None, :, None] & mask_w[None, None, :]

    acc = tl.zeros((CBLK, HBLK, WBLK), dtype=x_ptr.dtype.element_ty)
    for c in range(0, C):
        oc = c + tl.arange(0, CBLK)
        omask = (oc >= c) & mask_c
        offs_x = base + oc[:, None, None] * stride_c + h3 * stride_h + w3
        xmask = omask[:, None, None] & mask_h[None, :, None] & mask_w[None, None, :]
        xtile = tl.load(x_ptr + offs_x, mask=xmask, other=0.0)
        acc += xtile
        hval = (h3 + w3).to(acc.dtype)
        out = acc + hval
        tl.store(o_ptr + off3, out, mask=omask_o)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Reference operator for this episode: cumsum along dim 1 of a 4D
        # tensor [B, C, H, W], then add the stacked ij meshgrid of arange
        # over the trailing spatial dims, i.e. add (h + w) at each position.
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        CBLK = 16
        HBLK = max(1, min(16, triton.next_power_of_2(H)))
        WBLK = max(1, min(16, triton.next_power_of_2(W)))
        grid = (B * triton.cdiv(C, CBLK), triton.cdiv(H, HBLK), triton.cdiv(W, WBLK))
        _knn_dim1_kernel[grid](x, out, B, C, H, W,
                               CBLK=CBLK, HBLK=HBLK, WBLK=WBLK)
        return out
