import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_cumsum_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, Ci, Co, Hi, Wi, Ho, Wo,
    K, S, PAD,
    BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    oh0 = pid_oh * BLOCK_OH
    ow0 = pid_ow * BLOCK_OW

    oh = oh0 + tl.arange(0, BLOCK_OH)
    ow = ow0 + tl.arange(0, BLOCK_OW)

    # x strides (N, Ci, Hi, Wi) contiguous
    xs_n = Ci * Hi * Wi
    xs_ic = Hi * Wi
    xs_h = Wi

    # w strides (Ci, Co, K, K) contiguous
    ws_ic = Co * K * K
    ws_co = K * K
    ws_kh = K

    running = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=x_ptr.dtype.element_ty)

    for co in tl.range(0, Co):
        conv = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=x_ptr.dtype.element_ty)
        for ic in tl.range(0, Ci):
            for kh in tl.range(0, K):
                nh = oh + PAD - kh
                hi = nh // S
                mh = ((nh % S == 0) & (nh // S >= 0) & (nh // S < Hi))[:, None]
                for kw in tl.range(0, K):
                    nw = ow + PAD - kw
                    wi = nw // S
                    mw = ((nw % S == 0) & (nw // S >= 0) & (nw // S < Wi))[None, :]
                    m = mh & mw
                    wsc = tl.load(w_ptr + ic * ws_ic + co * ws_co + kh * ws_kh + kw)
                    base = x_ptr + pid_n * xs_n + ic * xs_ic
                    addr = base + hi[:, None] * xs_h + wi[None, :]
                    xv = tl.load(addr, mask=m, other=0.0)
                    conv += wsc * xv
        running += conv
        bval = tl.load(bias_ptr + co)
        tl.store(out_ptr + (pid_n * Co + co) * Ho * Wo + oh[:, None] * Wo + ow[None, :],
                 running + bval,
                 mask=(oh[:, None] < Ho) & (ow[None, :] < Wo))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._Ci = in_channels
        self._Co = out_channels
        self._K = kernel_size
        self._S = stride
        self._PAD = padding
        self._OPAD = output_padding

    def forward(self, x):
        N, Ci, Hi, Wi = x.shape
        Co = self._Co
        K = self._K
        S = self._S
        PAD = self._PAD
        OPAD = self._OPAD
        Ho = (Hi - 1) * S - 2 * PAD + K + OPAD
        Wo = (Wi - 1) * S - 2 * PAD + K + OPAD

        out = torch.empty((N, Co, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_OH = 8
        BLOCK_OW = 8
        grid = (N, triton.cdiv(Ho, BLOCK_OH), triton.cdiv(Wo, BLOCK_OW))

        w = self.conv_transpose.weight  # (Ci, Co, K, K)
        bias = self.bias.reshape(Co)

        _convT_cumsum_kernel[grid](
            x, w, bias, out,
            N, Ci, Co, Hi, Wi, Ho, Wo,
            K, S, PAD,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return out
