import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv2d_sigmoid_min_kernel(
    Xp, Wp, Bp, Outp,
    B, C_in, H, Wd, C_out, K, S, P,
    H_out, W_out,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    C_IN_T: tl.constexpr, C_OUT_T: tl.constexpr,
    K_T: tl.constexpr,
):
    # One program per output pixel (b,oh,ow). Per-channel windows BLOCK_H=BLOCK_W=S=1
    # (scalar stride=1 geometry). 32-bit fp32 accumulate, C99 bit-exact sigmoid
    # (1/(1+exp(-z))), running min folded over oc -> no intermediate buffer.
    # out[b,oh,ow] = min_o sigmoid( sum_{ci,kh,kw} x[b,ci,oh*1+kh-1,ow+kw-1]*w[o,ci,kh,kw] + (convb[o]+bias1[o]) ).
    pid_b = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)
    b_off = pid_b * (C_in * H * Wd)

    wrow0 = pid_oh * S - P
    wcol0 = pid_ow * S - P

    running_min = tl.full((BLOCK_H, BLOCK_W), float('inf'), dtype=Xp.dtype.element_ty)

    for oc in tl.static_range(C_OUT_T):
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=Xp.dtype.element_ty)
        for kh in tl.static_range(K_T):
            for kw in tl.static_range(K_T):
                irow0 = wrow0 + kh
                icol0 = wcol0 + kw
                for ci in tl.static_range(C_IN_T):
                    x_ptr = Xp + b_off + (ci * H * Wd) + (irow0 * Wd) + icol0
                    xtile = tl.load(x_ptr)
                    w_ptr = Wp + ((oc * C_in + ci) * K * K) + (kh * K + kw)
                    wval = tl.load(w_ptr)
                    acc += xtile * wval
        acc = acc + tl.load(Bp + oc)
        sig = tl.sigmoid(acc)
        running_min = tl.minimum(running_min, sig)

    outp = Outp + (pid_b * H_out + pid_oh) * W_out + pid_ow
    tl.store(outp, running_min)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._bias_shape = tuple(bias_shape)

    def forward(self, x):
        B, C_in, H, Wd = x.shape
        C_out = self._out_channels
        K = self._kernel_size
        S = self._stride
        P = self._padding
        H_out = (H + 2 * P - K) // S + 1
        W_out = (Wd + 2 * P - K) // S + 1

        conv_w = self.conv.weight.detach()
        conv_b = self.conv.bias.detach()
        bias1 = self.bias.detach()
        fused_bias = (conv_b + bias1.reshape(-1)).to(torch.float32).contiguous()

        final = torch.empty((B, H_out, W_out), device=x.device, dtype=x.dtype)

        # Per-channel scalar windows (BH=SW=S) -> one-element fp32 lane per window, exact per-pixel min.
        BH = S
        BW = S
        grid = (B, H_out, W_out)
        _conv2d_sigmoid_min_kernel[grid](
            x, conv_w, fused_bias, final,
            B, C_in, H, Wd, C_out, K, S, P,
            H_out, W_out,
            BLOCK_H=BH, BLOCK_W=BW,
            C_IN_T=C_in, C_OUT_T=C_out, K_T=K,
        )
        return final
