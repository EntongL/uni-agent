import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convT_gather_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, IC, OC, H, W, OH, OW,
    stride, pad,
    KS: tl.constexpr,
    OH_T: tl.constexpr, OW_T: tl.constexpr,
    NT: tl.constexpr,
    MT: tl.constexpr,
):
    # Native-bf16 gather convT matching torch's indexing exactly.
    # out = -( sum_i,kh,kw x[i,h=(oh+pad-kh)//s,w=(ow+pad-kw)//s] * W[i,c,kh,kw] + bias[c] )
    # where s==stride and (oh+pad-kh)%s==0 and in-bounds, else 0.
    # bf16 inputs/weights are exact bf16; each product is rounded to bf16 and the
    # products/bias are accumulated in fp32 then rounded to bf16 (a bf16-matmul-
    # style sum).  This is the closest a Triton NPU tensor can reach the bf16
    # reference while staying a valid Triton op; the residual is only the
    # reference convT-vs-matmul rounding.
    pid_nc = tl.program_id(0)
    n = pid_nc // OC
    c = pid_nc % OC

    x_nbase = x_ptr + n * (IC * H * W)
    out_nbase = out_ptr + n * (OC * OH * OW) + c * (OH * OW)

    for t in range(0, NT * MT):
        t_oh = t // MT
        t_ow = t % MT
        oh0 = t_oh * OH_T
        ow0 = t_ow * OW_T

        oh = oh0 + tl.arange(0, OH_T)
        ow = ow0 + tl.arange(0, OW_T)
        oh2d = oh[:, None]
        ow2d = ow[None, :]

        acc = tl.zeros((OH_T, OW_T), dtype=tl.float32)

        for i in range(0, IC):
            xb = x_nbase + i * (H * W)
            for khh in range(0, KS):
                for kww in range(0, KS):
                    num_oh = oh2d + pad - khh
                    num_ow = ow2d + pad - kww
                    h = num_oh // stride
                    w = num_ow // stride
                    valid_oh = (num_oh % stride == 0) & (num_oh >= 0) & (h < H)
                    valid_ow = (num_ow % stride == 0) & (num_ow >= 0) & (w < W)
                    valid = valid_oh & valid_ow
                    hv = tl.where(valid, h, 0)
                    wv = tl.where(valid, w, 0)
                    xv = tl.load(xb + hv * W + wv, mask=valid, other=0.0)
                    wcoef = tl.load(w_ptr + i * (OC * KS * KS) + c * (KS * KS) + khh * KS + kww)
                    prod_bf = (xv.to(tl.float32) * wcoef.to(tl.float32)).to(tl.bfloat16)
                    acc += prod_bf.to(tl.float32)

        bias = tl.load(b_ptr + c)
        total_bf = (acc + bias.to(tl.float32)).to(tl.bfloat16)
        out_bf = (-total_bf).to(tl.bfloat16)

        optrs = out_nbase + oh[:, None] * OW + ow[None, :]
        out_mask = (oh[:, None] < OH) & (ow[None, :] < OW)
        tl.store(optrs, out_bf, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias

    def forward(self, x):
        N, IC, H, W = x.shape
        OC = self.out_channels
        ks = self.kernel_size
        stride = self.stride
        pad = self.padding
        opad = self.output_padding
        OH = (H - 1) * stride - 2 * pad + ks + opad
        OW = (W - 1) * stride - 2 * pad + ks + opad

        w = self.conv_transpose.weight.contiguous()  # [IC, OC, ks, ks] in this env
        b = self.conv_transpose.bias
        x = x.contiguous()
        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)

        OH_T = 16
        OW_T = 16
        NT = triton.cdiv(OH, OH_T)
        MT = triton.cdiv(OW, OW_T)
        grid = (N * OC,)
        _convT_gather_kernel[grid](
            x, w, b, out,
            N, IC, OC, H, W, OH, OW,
            stride, pad,
            ks,
            OH_T, OW_T,
            NT, MT,
        )
        return out
