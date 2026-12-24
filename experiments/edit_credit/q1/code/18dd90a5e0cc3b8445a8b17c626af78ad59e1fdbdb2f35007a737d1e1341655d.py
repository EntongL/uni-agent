import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    C, H, W,
    Ht, Wt,
    PAD_T, PAD_L,
    BLOCK_W: tl.constexpr,
):
    # grid: (N, C). Each program handles one (n, c) plane, looping over Ht rows.
    n = tl.program_id(0)
    c = tl.program_id(1)

    x_plane = x_ptr + (n * C + c) * H * W
    out_plane = out_ptr + (n * C + c) * Ht * Wt

    w = tl.arange(0, BLOCK_W)
    w_in = w - PAD_L
    col_valid = (w_in >= 0) & (w_in < W)
    wc = tl.where(col_valid, w_in, 0)
    w_store_mask = w < Wt

    for h in tl.range(0, Ht):
        h_in = h - PAD_T
        h_valid = (h_in >= 0) & (h_in < H)
        hc = tl.where(h_valid, h_in, 0)

        wmask = (w < Wt) & col_valid & h_valid
        xval = tl.load(x_plane + hc * W + wc, mask=wmask, other=0.0)

        pos = tl.where(xval > 0, 1.0, 0.0)
        neg = tl.where(xval < 0, -1.0, 0.0)
        s = pos + neg
        s = tl.where(wmask, s, 0.0)
        s = s.to(out_ptr.dtype.element_ty)

        tl.store(out_plane + h * Wt + w, s, mask=w_store_mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.value  # F.pad: (left, right, top, bottom)
        Ht = H + pad_t + pad_b
        Wt = W + pad_l + pad_r
        out = torch.empty((N, C, Ht, Wt), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(Wt)
        grid = (N, C)

        _pad_sign_kernel[grid](
            x, out,
            C, H, W,
            Ht, Wt,
            pad_t, pad_l,
            BLOCK_W=BLOCK_W,
        )
        return out
