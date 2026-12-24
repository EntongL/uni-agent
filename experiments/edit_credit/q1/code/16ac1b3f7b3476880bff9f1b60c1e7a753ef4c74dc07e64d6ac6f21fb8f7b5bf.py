import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    in_ptr, out_ptr,
    B, C, H_in, W_in, H_out, W_out,
    PT: tl.constexpr, PL: tl.constexpr,
    BLK: tl.constexpr,
):
    b = tl.program_id(0)

    HW_in = H_in * W_in
    HW_out = H_out * W_out
    CHW_in = C * HW_in
    CHW_out = C * HW_out
    in_base0 = b * CHW_in
    out_base0 = b * CHW_out

    for e in tl.range(0, CHW_out, BLK):
        i = e + tl.arange(0, BLK)
        valid = i < CHW_out
        c = i // HW_out
        rem = i - c * HW_out
        oh = rem // W_out
        ow = rem - oh * W_out
        ih = oh - PT
        iw = ow - PL
        src_ok = valid & (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
        src_idx = in_base0 + c * HW_in + ih * W_in + iw
        val = tl.load(in_ptr + src_idx, mask=src_ok, other=0.0)
        sgn = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        tl.store(out_ptr + out_base0 + i, sgn, mask=valid)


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

        BLK = 1024
        _pad_sign_kernel[(B,)](
            x, out,
            B, C, H, W, H_out, W_out,
            PT=pt, PL=pl,
            BLK=BLK,
        )
        return out
