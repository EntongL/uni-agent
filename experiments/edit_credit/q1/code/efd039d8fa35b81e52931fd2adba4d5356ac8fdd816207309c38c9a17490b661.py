import math

import torch
import triton
import triton.language as tl


_PI_OVER_180 = math.pi / 180.0


@triton.jit
def _fused_triu_deg2rad_conv2d_bias(
    X,        # *fp32 (N, C, H, W) raw input
    WT,       # *fp32 (OC, C, KH, KW) conv weight (contiguous)
    CB,       # *fp32 (OC,) conv2d internal bias (contiguous)
    SB,       # *fp32 (OC,) separate self.bias flattened (contiguous)
    OUT,      # *fp32 (N, OC, OH, OW)
    N, C, H, W,
    OC, KH, KW,
    OH, OW,
    OFFSET,
    DEG2RAD_F,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_ocn = tl.program_id(2)

    oh0 = pid_oh * BLOCK_OH
    ow0 = pid_ow * BLOCK_OW

    oh_off = oh0 + tl.arange(0, BLOCK_OH)
    ow_off = ow0 + tl.arange(0, BLOCK_OW)

    n = pid_ocn // OC
    oc = pid_ocn % OC

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=tl.float32)

    for ic in tl.range(0, C):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                ih = oh_off + kh
                iw = ow_off + kw

                w_ptr = WT + ((oc * C + ic) * KH + kh) * KW + kw
                wval = tl.load(w_ptr)

                x_base = X + ((n * C + ic) * H) * W
                ptrs = x_base + ih[:, None] * W + iw[None, :]

                m_ih = (ih >= 0) & (ih < H)
                m_iw = (iw >= 0) & (iw < W)
                load_mask = m_ih[:, None] & m_iw[None, :]

                xv = tl.load(ptrs, mask=load_mask, other=0.0)
                triu_keep = (iw[None, :] >= (ih[:, None] + OFFSET))
                xv = xv * DEG2RAD_F
                xv = tl.where(triu_keep & load_mask, xv, 0.0)

                acc += xv * wval

    cbval = tl.load(CB + oc)
    sbval = tl.load(SB + oc)
    acc += (cbval + sbval)

    out_base = OUT + ((n * OC + oc) * OH) * OW
    optrs = out_base + oh_off[:, None] * OW + ow_off[None, :]
    store_mask = (oh_off < OH)[:, None] & (ow_off < OW)[None, :]
    tl.store(optrs, acc, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple, offset: int = 0):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self._bias_shape = tuple(bias_shape)
        self.offset = int(offset)
        # Consume RNG in EXACTLY the reference order so a shared seed yields bit-identical params:
        # 1) torch.nn.Conv2d(...) -> resets conv.weight then conv.bias
        # 2) torch.nn.Parameter(torch.randn(bias_shape)) -> self.bias
        self._conv2d = torch.nn.Conv2d(in_channels, out_channels, self._kernel_size)
        self.bias = torch.nn.Parameter(torch.randn(self._bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OC = self._out_channels
        KH, KW = self._kernel_size
        OH = H - KH + 1
        OW = W - KW + 1

        wt = self._conv2d.weight.detach().to(torch.float32).contiguous()
        cb = self._conv2d.bias.detach().to(torch.float32).reshape(OC).contiguous()
        sb = self.bias.detach().to(torch.float32).reshape(OC).contiguous()

        xc = x.to(torch.float32).contiguous()
        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_OH = 32
        BLOCK_OW = 64
        grid_oh = triton.cdiv(OH, BLOCK_OH)
        grid_ow = triton.cdiv(OW, BLOCK_OW)
        grid_ocn = OC * N

        _fused_triu_deg2rad_conv2d_bias[(grid_oh, grid_ow, grid_ocn)](
            xc, wt, cb, sb, out,
            N, C, H, W,
            OC, KH, KW,
            OH, OW,
            self.offset,
            _PI_OVER_180,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
        )
        return out
