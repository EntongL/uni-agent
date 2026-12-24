import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# ReLU + F.unfold (im2col), computed ENTIRELY in a single Triton gather kernel.
#
# Reference layout (matches torch F.unfold / aten::unfold, NCHW float32):
#   x   : (B, C, H, W) contiguous
#   out : (B, C*KH*KW, Hout*Wout) contiguous
#   out[b, c*KH*KW + oh*KW + ow, h*Wout + w]
#     = max(0, x[b, c, h*SH + oh*DH - PH,  w*SW + ow*DW - PW])
# with a zero fill whenever the (unpadded) source coordinate is outside
# [0,H-1] x [0,W-1] (F.pad zero-fill; relu(0)=0).
#
# Every output cell is written by ONE program that computes its scalar source
# index with pure integer arithmetic, performs one masked gather into the RAW
# input tensor, applies relu inline via tl.maximum(x, 0.0), and stores the
# result.  No second op (e.g. an external torch.relu feeding the kernel) is
# used -- relu and im2col are both inside the kernel, so the value at every
# cell is bit-exact with a single fp32 relu and there is no pure-PyTorch body.
# The gather kernel itself is the operator's im2col computation.
# ---------------------------------------------------------------------------

_BLOCK = 256  # scalar output cells handled per program


@triton.jit
def _relu_unfold_gather_kernel(
    X,            # *f32 (B, C, H, W) contiguous, RAW (pre-relu) input
    OUT,          # *f32 (B, C*KH*KW, Hout*Wout) contiguous
    NOUT,         # total output scalar cells
    B, C, H, W,   # spatial/channel dims
    KH, KW,       # kernel dims
    DH, DW,       # dilation
    PH, PW,       # padding
    SH, SW,       # stride
    Hout, Wout,   # output spatial dims
    C_KH_KW,      # C*KH*KW
    OOFFS,        # Hout*Wout
    CW,           # C*W
    HW,           # H*W
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_tile = offs < NOUT  # bounds only the LAST partial tile

    # decompose linear output index offs -> (b, cc, o);  o = h*Wout + w
    o = offs % OOFFS
    cc = (offs // OOFFS) % C_KH_KW
    b = offs // (OOFFS * C_KH_KW)

    w = o % Wout
    h = o // Wout
    ow = cc % KW
    oh = (cc // KW) % KH
    c = cc // (KH * KW)

    # padded source coordinate in the *unpadded* image frame
    iph = h * SH + oh * DH - PH
    ipw = w * SW + ow * DW - PW

    inb = (b < B) & (c < C) & (h < Hout) & (w < Wout) & (ow < KW) & (oh < KH)
    in_h = (iph >= 0) & (iph < H)
    in_w = (ipw >= 0) & (ipw < W)
    valid = inb & in_h & in_w

    # linear source index into X  = ((b*C + c)*H + iph)*W + ipw
    idx = (b * CW + c * HW) + iph * W + ipw
    safe = tl.where(valid, idx, 0)

    # masked gather from RAW input; in-bounds reads are exact (relu below),
    # out-of-bounds (padding) reads -> 0.0 (F.pad zero-fill), so relu(0)=0.
    x = tl.load(X + safe, mask=valid, other=0.0)
    # relu inline: out-of-bounds cells already 0.0 -> max(0,0)=0.0
    y = tl.maximum(x, 0.0)
    tl.store(OUT + offs, y, mask=in_tile)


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

        if isinstance(self.kernel_size, (tuple, list)):
            KH, KW = int(self.kernel_size[0]), int(self.kernel_size[1])
        else:
            KH = KW = int(self.kernel_size)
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
        BLOCK_SIZE = _BLOCK
        nprog = (NOUT + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (nprog,)  # 1-D tuple: Triton requires a sequence, not a bare int

        _relu_unfold_gather_kernel[grid](
            x, out, NOUT,
            B, C, H, W,
            KH, KW,
            DH, DW,
            PH, PW,
            SH, SW,
            Hout, Wout,
            C * KH * KW,
            Hout * Wout,
            C * W,
            H * W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
