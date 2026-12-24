import math

import torch
import triton
import triton.language as tl


# deg2rad factor
_PI_OVER_180 = 3.14159265358979323846 / 180.0


@triton.jit
def _conv2d_triu_deg2rad_kernel(
    X,          # *fp32 (N, C, H, W) raw input
    WGT,        # *fp32 (OC, C, KH, KW) conv weight
    BIAS,       # *fp32 (OC,)
    OUT,        # *fp32 (N, OC, OH, OW)
    N, C, H, W,
    OC, KH, KW,
    OH, OW,
    OFFSET,
    DEG2RAD_F,  # pi/180 folded constant (pass as runtime for fp precision match)
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    IC_BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)   # over OH tiles
    pid_n = tl.program_id(1)   # over OW tiles
    pid_oc = tl.program_id(2)  # over OC
    pid_bn = tl.program_id(3)  # over N

    oh0 = pid_m * BLOCK_OH
    ow0 = pid_n * BLOCK_OW

    # output element index tiles
    oh_off = oh0 + tl.arange(0, BLOCK_OH)
    ow_off = ow0 + tl.arange(0, BLOCK_OW)

    oc = pid_oc
    n = pid_bn

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=tl.float32)

    # loops over ic, kh, kw
    for ic in tl.range(0, C):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                # input spatial indices
                ih = oh_off + kh      # (BLOCK_OH,)
                iw = ow_off + kw      # (BLOCK_OW,)

                # load weight scalar WGT[oc, ic, kh, kw]
                w_ptr = WGT + ((oc * C + ic) * KH + kh) * KW + kw
                wval = tl.load(w_ptr)

                # input base for this (n, ic)
                # X layout (N, C, H, W): index = ((n*C + ic)*H + ih)*W + iw
                x_base = X + ((n * C + ic) * H) * W
                # 2D pointer tile
                ptrs = x_base + ih[:, None] * W + iw[None, :]

                # boundary masks for input loads (ih in [0,H), iw in [0,W))
                mask_ih = (ih >= 0) & (ih < H)
                mask_iw = (iw >= 0) & (iw < W)
                load_mask = mask_ih[:, None] & mask_iw[None, :]

                xv = tl.load(ptrs, mask=load_mask, other=0.0)

                # triu on last-2 dims (H, W): keep element (ih, iw) if iw >= ih + OFFSET
                triu_keep = (iw[None, :] >= (ih[:, None] + OFFSET))
                # deg2rad multiply folded
                xv = xv * DEG2RAD_F
                xv = tl.where(triu_keep & load_mask, xv, 0.0)

                acc += xv * wval

    # add bias[oc]
    bval = tl.load(BIAS + oc)
    acc += bval

    # store OUT[n, oc, oh, ow]
    out_base = OUT + ((n * OC + oc) * OH) * OW
    optrs = out_base + oh_off[:, None] * OW + ow_off[None, :]
    store_mask = (oh_off < OH)[:, None] & (ow_off < OW)[None, :]
    tl.store(optrs, acc, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple, offset: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.bias_shape = tuple(bias_shape)
        self.offset = offset
        self._conv2d = torch.nn.Conv2d(in_channels, out_channels, self.kernel_size)
        # Register the real conv weight as a buffer-like parameter source and our bias param
        # We keep torch conv to materialize weight with same init distribution as reference;
        # but computation happens in Triton. Register weight tensor for retrieval.
        self._wt_ref = self._conv2d.weight
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W) fp32
        N, C, H, W = x.shape
        OC = self.out_channels
        KH, KW = self.kernel_size
        OH = H - KH + 1
        OW = W - KW + 1

        # weight: conv2d weight shape (OC, C, KH, KW); contiguous
        wgt = self._wt_ref.detach().contiguous()
        bias2d = self.bias.detach().reshape(OC).contiguous()

        # Precompute weight in fp32 contiguous
        wgt_f = wgt.to(torch.float32).contiguous()
        bias_f = bias2d.to(torch.float32).contiguous()

        xc = x.contiguous()

        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_OH = 32
        BLOCK_OW = 64

        grid_m = triton.cdiv(OH, BLOCK_OH)
        grid_n = triton.cdiv(OW, BLOCK_OW)

        _conv2d_triu_deg2rad_kernel[(grid_m, grid_n, OC, N)](
            xc, wgt_f, bias_f, out,
            N, C, H, W,
            OC, KH, KW,
            OH, OW,
            self.offset,
            _PI_OVER_180,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
            IC_BLOCK=C,
        )
        return out
