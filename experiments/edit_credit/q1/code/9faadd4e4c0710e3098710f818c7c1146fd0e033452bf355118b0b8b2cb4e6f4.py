import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    H, W, C,
    OH, OW, SH, SW, KH, KW,
    BC, BK, N,
):
    pid = tl.program_id(0)
    b = pid // N
    flat = pid % N
    oh = flat // OW
    ow = flat % OW

    top_h = oh * SH
    left_w = ow * SW

    cc = tl.arange(0, BC)
    kk = tl.arange(0, BK)
    kh = kk // BK
    kw = kk % BK

    y = (top_h + (kh * KH))
    xw = (left_w + (kw * KW))
    okc = cc < C
    oky = (y >= 0) & (y < H)
    okx = (xw >= 0) & (xw < W)
    ok = okc & oky & okx
    ok = tl.broadcast_to(ok, (BC, BK))

    base = b * C * H * W
    addr = base + cc * H * W + y * W + xw
    src = tl.load(x_ptr + addr, mask=ok, other=0.0)
    src = tl.where(ok, src, 1.0)
    a = tl.prod(src, axis=0)
    a = tl.reshape(a, (BK, BK))
    val = tl.prod(a, axis=1)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.KH = int(kernel_size[0]); self.KW = int(kernel_size[1])
        self.DH = int(dilation[0]); self.DW = int(dilation[1])
        self.PH = int(padding[0]); self.PW = int(padding[1])
        self.SH = int(stride[0]); self.SW = int(stride[1])

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.KH, self.KW
        DH, DW = self.DH, self.DW
        PH, PW = self.PH, self.PW
        SH, SW = self.SH, self.SW
        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        dev = x.device
        out = torch.empty((B, OH * OW), dtype=x.dtype, device=dev)

        BC = triton.next_power_of_2(C)
        BK = triton.next_power_of_2(max(1, (KH * KW) // 2))
        N = OH * OW
        grid = (B * N,)
        _unfold_prod_kernel[grid](
            x, out, H, W, C, OH, OW, SH, SW, KH, KW, BC, BK, N,
        )
        return out
