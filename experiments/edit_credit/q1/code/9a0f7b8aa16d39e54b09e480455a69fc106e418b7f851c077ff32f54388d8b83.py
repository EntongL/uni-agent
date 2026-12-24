import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    in_ptr, out_ptr,
    C, H_in, W_in, H_out, W_out,
    PT: tl.constexpr, PL: tl.constexpr,
    BR: tl.constexpr, BC: tl.constexpr,
):
    b = tl.program_id(0)
    r0 = tl.program_id(1)
    c0 = tl.program_id(2)

    r_off = r0 + tl.arange(0, BR)
    c_off = c0 + tl.arange(0, BC)
    r_mask = r_off < H_out
    c_mask = c_off < W_out

    r_masked = tl.where(r_mask, r_off, 0)
    c_masked = tl.where(c_mask, c_off, 0)

    ih = r_masked - PT
    iw = c_masked - PL
    src_ok = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)

    HW_in = H_in * W_in
    HW_out = H_out * W_out
    CHW_in = C * HW_in
    CHW_out = C * HW_out

    for c in tl.range(0, C):
        in_base = b * CHW_in + c * HW_in
        out_base = b * CHW_out + c * HW_out

        src_off = in_base + tl.where(src_ok, ih * W_in + iw, 0)
        val = tl.load(in_ptr + src_off,
                      mask=src_ok & r_mask[:, None] & c_mask[None, :], other=0.0)
        sgn = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        dst_off = out_base + r_masked[:, None] * W_out + c_masked[None, :]
        tl.store(out_ptr + dst_off, sgn, mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pl, pr, pt, pb = self.value
        H_out = H + pt + pb
        W_out = W + pl + pr
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BR = 32
        BC = 32
        grid = (B, triton.cdiv(H_out, BR), triton.cdiv(W_out, BC))
        _pad_sign_kernel[grid](
            x, out,
            C, H, W, H_out, W_out,
            PT=pt, PL=pl,
            BR=BR, BC=BC,
        )
        return out
