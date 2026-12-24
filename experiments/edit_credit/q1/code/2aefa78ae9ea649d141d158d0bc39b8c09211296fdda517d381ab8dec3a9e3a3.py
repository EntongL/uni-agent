import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_flat_kernel(
    x_ptr,        # (B, F, H, W) contiguous input
    bias_ptr,     # (OC,) effectively (OC,1,1); we index bias_ptr[o] via bias_flat
    out_ptr,      # (B, OC, H, W) contiguous output
    B, OC, H, W,
    TOTAL,        # total output elements = B*OC*H*W
    x_sb, x_sf, x_sh, x_sw,   # input strides
    ob_sb, ob_sf, ob_sh, ob_sw,  # output strides
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    blk_start = pid * BLK
    offs = blk_start + tl.arange(0, BLK)
    m = offs < TOTAL

    # decompose flat output index idx = ((b*OC + oc)*H + h)*W + w
    idx = offs
    w = idx % W
    r0 = idx // W
    h = r0 % H
    bo2 = r0 // H          # b*OC + oc
    oc = bo2 % OC
    b = bo2 // OC

    # linear input address for value channel oc and gate channel oc+OC
    lin_a = b * x_sb + oc * x_sf + h * x_sh + w * x_sw
    lin_b = lin_a + OC * x_sf
    lin_o = b * ob_sb + oc * ob_sf + h * ob_sh + w * ob_sw

    a = tl.load(x_ptr + lin_a, mask=m, other=0.0)
    bg = tl.load(x_ptr + lin_b, mask=m, other=0.0)

    bv_off = (bo2 % OC)
    bv = tl.load(bias_ptr + bv_off, mask=m, other=0.0)

    val = a * tl.sigmoid(bg)
    val = tl.abs(val) + bv

    tl.store(out_ptr + lin_o, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.in_features = int(in_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        OC = F // 2
        BLK = 1024

        xc = x.contiguous()
        out = torch.empty((B, OC, H, W), device=xc.device, dtype=xc.dtype).contiguous()
        bias_flat = self.bias.reshape(OC)  # (OC,1,1) -> (OC,) contiguous

        TOTAL = B * OC * H * W
        grid = (triton.cdiv(TOTAL, BLK),)
        _glu_abs_bias_flat_kernel[grid](
            xc, bias_flat, out,
            B, OC, H, W,
            TOTAL,
            xc.stride(0), xc.stride(1), xc.stride(2), xc.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLK=BLK,
        )
        return out
