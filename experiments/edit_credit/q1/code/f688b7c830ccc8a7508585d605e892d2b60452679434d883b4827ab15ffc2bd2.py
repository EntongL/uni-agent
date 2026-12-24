import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_mean_kernel(
    in_ptr, out_ptr,
    B, C, H, W, r,
    Cin,          # C * r * r
    Hr, Wr,       # H*r, W*r
    spatial_flat, # Hr * Wr
    HW,           # H * W
    BLOCK_O: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NC,           # number of c blocks (== C padded handled via mask)
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    # flattened spatial output tile indices
    o_base = pid_o * BLOCK_O
    offs_o = o_base + tl.arange(0, BLOCK_O)
    o_mask = offs_o < spatial_flat

    h_out = offs_o // Wr
    w_out = offs_o % Wr
    row_in = h_out // r
    col_in = w_out // r
    dr = h_out % r
    dw = w_out % r
    sub = dr * r + dw  # spatial sub-index within the r^2 block

    # c blocks over full C
    c_acc = tl.zeros((BLOCK_O,), dtype=in_ptr.dtype.element_ty)

    for cb in range(0, NC):
        offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = offs_c < C
        # input channel for (o, c): ch = c*r^2 + sub[o]
        ch = offs_c[:, None] * (r * r) + sub[None, :]
        cmask2d = cmask[:, None] & o_mask[None, :]
        # offset = b*Cin*HW + ch*HW + row_in*W + col_in
        offs_in = (pid_b * Cin * HW + ch * HW
                   + row_in[None, :] * W + col_in[None, :])
        ptrs = in_ptr + offs_in
        vals = tl.load(ptrs, mask=cmask2d, other=0.0)
        c_acc += tl.sum(vals, axis=0)

    c_acc = c_acc / C
    out_offs = pid_b * spatial_flat + offs_o
    tl.store(out_ptr + out_offs, c_acc, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        r = self.r
        B, Cin, H, W = x.shape
        r2 = r * r
        C = Cin // r2
        Hr = H * r
        Wr = W * r
        spatial_flat = Hr * Wr
        HW = H * W

        out = torch.empty((B, 1, Hr, Wr), device=x.device, dtype=x.dtype)
        out_flat = out.view(B, spatial_flat)

        BLOCK_O = 32
        BLOCK_C = max(1, triton.next_power_of_2(C))
        NC = (C + BLOCK_C - 1) // BLOCK_C

        # Ensure grid sizes are sane; loop over spatial tiles with fixed batch grid
        grid = (B, triton.cdiv(spatial_flat, BLOCK_O))
        _pixel_shuffle_mean_kernel[grid](
            x, out_flat,
            B, C, H, W, r,
            Cin, Hr, Wr, spatial_flat, HW,
            BLOCK_O=BLOCK_O, BLOCK_C=BLOCK_C, NC=NC,
        )
        return out
