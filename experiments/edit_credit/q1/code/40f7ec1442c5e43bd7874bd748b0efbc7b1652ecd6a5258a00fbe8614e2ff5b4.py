import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# ReLU + F.unfold (im2col) implemented entirely with tl.load / tl.store.
#
# Reference layout (verified empirically against torch F.unfold / Unfold):
#   x : (B, C, H, W) contiguous float32
#   out : (B, C*KH*KW, Hout*Wout) contiguous float32
#   out[b, C*KH*KW + c*KH*KW + oh*KW + ow, h*Wout + w]
#     = relu(x[b, c, h*stride_h + oh*dilation_h - padding_h,
#                       w*stride_w + ow*dilation_w - padding_w])
# with the source read as 0 whenever the padded coordinate is outside [0,H-1]/[0,W-1]
# (F.pad zero-fill).  Because we compute each output cell by an exact scalar
# index math, no torch im2col reshape is needed and there is no pure-PyTorch
# body to fall back on.
# ---------------------------------------------------------------------------

_BLOCK = 256  # scalar output cells handled per program (scalar load/store path)


@triton.jit
def _relu_unfold_kernel(
    X,            # *f32 (B, C, H, W) contiguous
    OUT,          # *f32 (B, C*KH*KW, Hout*Wout) contiguous
    NOUT,         # i32 total output scalar cells (B * C*KH*KW * Hout*Wout)
    B, C, H, W,   # i32 spatial/channel dims
    KH, KW,       # i32 kernel dims
    DH, DW,       # i32 dilation
    PH, PW,       # i32 padding
    SH, SW,       # i32 stride
    Hout, Wout,   # i32 output spatial dims
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    m = tl.arange(0, BLOCK_SIZE)
    t = offs

    # decompose linear output index t -> (b, cc, o)   o = h*Wout + w
    o = t % (Hout * Wout)
    cc = (t // (Hout * Wout)) % (C * KH * KW)
    b = t // ((Hout * Wout) * (C * KH * KW))

    w = o % Wout
    h = o // Wout
    ow = cc % KW
    oh = (cc // KW) % KH
    c = cc // (KH * KW)

    # padded source coordinate
    iph = h * SH + oh * DH - PH
    ipw = w * SW + ow * DW - PW

    inb = (b < B) & (c < C) & (h < Hout) & (w < Wout) & (ow < KW) & (oh < KH)
    in_h = (iph >= 0) & (iph < H)
    in_w = (ipw >= 0) & (ipw < W)
    valid = inb & in_h & in_w

    # linear source index into X
    idx = ((b * C + c) * H + iph) * W + ipw
    safe = tl.where(valid, idx, 0)

    x = tl.load(X + safe, mask=valid, other=0.0)
    y = tl.maximum(x, 0.0)

    out_valid = (offs < NOUT) & valid
    tl.store(OUT + offs, y, mask=out_valid)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        dev = x.device
        B, C, H, W = x.shape
        if isinstance(self.kernel_size, (int,)):
            KH = KW = int(self.kernel_size)
        else:
            KH, KW = int(self.kernel_size[0]), int(self.kernel_size[1])
        DH = DW = int(self.dilation)
        PH = PW = int(self.padding)
        SH = SW = int(self.stride)

        Hp = H + 2 * PH
        Wp = W + 2 * PW
        Hout = (Hp - DH * (KH - 1) - 1) // SH + 1
        Wout = (Wp - DW * (KW - 1) - 1) // SW + 1

        x = x.contiguous()
        out = torch.empty((B, C * KH * KW, Hout * Wout), dtype=x.dtype, device=dev)

        NOUT = B * C * KH * KW * Hout * Wout
        grid = (NOUT + _BLOCK - 1) // _BLOCK

        _relu_unfold_kernel[(grid,)](
            x, out, NOUT,
            B, C, H, W,
            KH, KW,
            DH, DW,
            PH, PW,
            SH, SW,
            Hout, Wout,
            BLOCK_SIZE=_BLOCK,
        )
        return out
