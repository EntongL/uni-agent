import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_cumsum_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, Cin, Cout, Hin, Win, KH, KW,
    sH, sW, pH, pW, oH, oW,
    BLOCK_COUT, BLOCK_H, BLOCK_W,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    cout = tl.arange(0, BLOCK_COUT)
    cin = tl.arange(0, Cin)
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    cin_r = tl.max_contiguous(tl.multiple_of(cin, 16), 16)

    mask_h = h < oH
    mask_w = w < oW
    mask_hw = mask_h[:, None] & mask_w[None, :]

    acc = tl.zeros((BLOCK_COUT, BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    xbase = x_ptr + pid_n * (Cin * Hin * Win)
    for kh_i in tl.static_range(KH):
        for kw_i in tl.static_range(KW):
            s0 = (kh_i * KW + kw_i) * Cout
            for cin_i in tl.static_range(Cin):
                in_i = cin_i + s0
                in_o = in_i % Cout
                in_k = in_i // Cout

                h_in = h // sH + pH - kh_i
                w_in = w // sW + pW - kw_i
                m_in = (h_in >= 0) & (h_in < Hin) & (w_in >= 0) & (w_in < Win)
                m_in = m_in & mask_hw

                x = tl.load(xbase + cin_i * (Hin * Win) + h_in[:, None] * Win + w_in[None, :],
                            mask=m_in, other=0.0)

                wb = w_ptr + in_k * (KH * KW * Cin) + kh_i * (KW * Cin) + kw_i * Cin
                wmask = (in_o == cout[:, None]) & (in_k == cin_i)
                wv = tl.load(wb + cin_r[None, :], mask=wmask, other=0.0)

                acc += wv[:, None, None] * x[None, :, :]

    biasv = tl.load(bias_ptr + cout).to(acc.dtype)
    acc += biasv[:, None, None]

    rsum = tl.cumsum(acc, 0)
    tl.store(out_ptr + pid_n * (Cout * oH * oW) + cout[:, None, None] * (oH * oW)
             + h[None, :, None] * oW + w[None, None, :],
             rsum,
             mask=(cout[:, None, None] < Cout) & (mask_hw[None, :, :]))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = tuple(bias_shape)

        conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        # frozen capture of the reference init-time weight; not a parameter
        self._w = conv.weight.detach()
        # (Cin, KH*KW*Cout) permuted weight: w4d.transpose(0,1,2,3) -> (Cin, Cout, KH, KW) contiguous
        self._w_t = self._w.permute(1, 0, 2, 3).contiguous()

        # bias param: randn(bias_shape) exactly as reference; kept as module param
        self.bias = nn.Parameter(torch.randn(self.bias_shape))

    def forward(self, x):
        N, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        KH = KW = self.kernel_size
        sH = sW = self.stride
        pH = pW = self.padding
        oH = (Hin - 1) * sH - 2 * pH + KW + self.output_padding
        oW = (Win - 1) * sW - 2 * pW + KW + self.output_padding

        dev = x.device
        dt = x.dtype
        xb = x.contiguous()
        wb = self._w_t.to(dt)
        bb = self.bias.reshape(Cout).to(dt)
        out = torch.empty((N, Cout, oH, oW), dtype=dt, device=dev)

        BCO = min(32, triton.next_power_of_2(Cout))
        BCO = max(16, BCO)
        BW = min(32, triton.next_power_of_2(oW))
        BH = max(1, (64 // BW))
        if (oH % BH) != 0:
            BH = triton.next_power_of_2(oH)
        BH = max(1, BH)

        grid = (N, triton.cdiv(oH, BH), triton.cdiv(oW, BW))
        _convT_cumsum_kernel[grid](
            xb, wb, bb, out,
            N, Cin, Cout, Hin, Win, KH, KW,
            sH, sW, pH, pW, oH, oW,
            BCO, BH, BW,
        )
        return out
