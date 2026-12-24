import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_t_kernel(
    X, W, B, OUT,
    O, H, Wd, Hout, Wout,
    KH: tl.constexpr, KW: tl.constexpr, IC: tl.constexpr,
    NH: tl.constexpr, NW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BI: tl.constexpr, BO: tl.constexpr,
):
    pid = tl.program_id(0)          # batch n
    pid_oh = tl.program_id(1)       # (o, ph) folded
    pid_w = tl.program_id(2)        # wo block

    o = pid_oh // NH
    ph = pid_oh % NH
    ho = ph * BO + tl.arange(0, BO)
    wo = pid_w * BI + tl.arange(0, BI)
    i = tl.arange(0, IC)

    # acc shape [BI, BO, IC, 1]: acc[wo][ho][i][0] = sum over (kh,kw) x[ho,wo,i]*w[o,kh,kw,i]
    acc = tl.zeros((BI, BO, IC, 1), dtype=X.dtype.element_ty)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            hi = (ho - (KH - 1) + kh) // 2
            wi = (wo - (KW - 1) + kw) // 2
            # in_mask[hi_idx][wo_idx] : whether the source input cell (hi,wi) is in-bounds
            in_mask = (hi >= 0)[None, :] & (hi < H)[None, :] & \
                      (wi >= 0)[:, None] & (wi < Wd)[:, None]
            x_off = (pid * IC + i)[None, None, :, None] * H * Wd \
                    + hi[None, :, None, None] * Wd + wi[:, None, None, None]
            xv = tl.load(X + x_off, mask=in_mask[:, :, None, None], other=0.0)
            w_off = ((o * KH + kh) * KW + kw) * IC + i
            wv = tl.load(W + w_off)
            acc += xv * wv[None, None, :, None]

    # reshape keeps every dim 2D (no scalar axes) so it is inferable by any method:
    #   [BI,BO,IC,1] -> [BI*BO, IC] -> (sum IC) -> [BI*BO] -> [BI, BO]
    acc = tl.reshape(acc, (BI * BO, IC))
    acc = tl.sum(acc, 1)
    acc = tl.reshape(acc, (BI, BO))

    if HAS_BIAS:
        bv = tl.load(B + o)
        acc = acc + bv

    out_off = (pid * O + o) * Hout * Wout + wo[:, None] * Wout + ho[None, :]
    out_mask = (wo >= 0)[:, None] & (wo < Wout)[:, None] & \
               (ho >= 0)[None, :] & (ho < Hout)[None, :]
    tl.store(OUT + out_off, -acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        # Same RNG sequence as the reference Model -> identical conv weight/bias,
        # read live so the Triton conv uses the exact reference parameters.
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        N, I, H, Wd = x.shape
        O = self.out_channels
        KH = KW = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        Hout = (H - 1) * S - 2 * P + KH + OP
        Wout = (Wd - 1) * S - 2 * P + KW + OP

        w = self.conv.weight
        b = self.conv.bias
        out = torch.empty((N, O, Hout, Wout), dtype=x.dtype, device=x.device)

        BI = 16
        BO = 16
        NH = triton.cdiv(Hout, BO)
        NW = triton.cdiv(Wout, BI)
        grid = (N, O * NH, NW)
        _conv_t_kernel[grid](
            x, w, b, out,
            O, H, Wd, Hout, Wout,
            KH=KH, KW=KW, IC=I, NH=NH, NW=NW,
            HAS_BIAS=self.bias, BI=BI, BO=BO,
        )
        return out
