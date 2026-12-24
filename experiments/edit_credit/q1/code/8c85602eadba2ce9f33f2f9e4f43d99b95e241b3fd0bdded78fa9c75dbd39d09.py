import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad2d_gt_kernel(
    x_ptr, out_ptr,
    B, C, H, W, Ho, Wo,
    pad_top, pad_left,
    threshold,
    S_HOWO,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * Ho * Wo
    mask = offs < total

    # out linear index i -> b, c, ho, wo for output shape (B, C, Ho, Wo)
    bc = offs // S_HOWO          # b*C + c
    s = offs % S_HOWO            # ho*Wo + wo
    b = bc // C
    c = bc % C
    ho = s // Wo
    wo = s % Wo

    h = ho - pad_top
    w = wo - pad_left

    hvalid = (h >= 0) & (h < H)
    wvalid = (w >= 0) & (w < W)
    valid = hvalid & wvalid & mask

    # source linear index into contiguous x (B, C, H, W)
    src = ((b * C + c) * H + h) * W + w
    src_safe = tl.where(valid, src, 0)

    xv = tl.load(x_ptr + src_safe, mask=valid, other=0.0)
    res = (xv > threshold) & valid
    res_i8 = tl.where(res, 1, 0).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + offs, res_i8, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size = (pad_w_left, pad_w_right, pad_h_top, pad_h_bottom)
        pl, pr, pt, pb = padding_size
        self.pad_left = pl
        self.pad_right = pr
        self.pad_top = pt
        self.pad_bottom = pb
        self.threshold = threshold

    def forward(self, x):
        B, C, H, W = x.shape
        pad_top = self.pad_top
        pad_left = self.pad_left
        Ho = H + self.pad_top + self.pad_bottom
        Wo = W + self.pad_left + self.pad_right

        dev = x.device
        out_u8 = torch.empty((B, C, Ho, Wo), dtype=torch.int8, device=dev)

        S_HOWO = Ho * Wo
        total = B * C * Ho * Wo
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _zeropad2d_gt_kernel[grid](
            x, out_u8,
            B, C, H, W, Ho, Wo,
            pad_top, pad_left,
            self.threshold,
            S_HOWO,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_u8.view(torch.bool)
