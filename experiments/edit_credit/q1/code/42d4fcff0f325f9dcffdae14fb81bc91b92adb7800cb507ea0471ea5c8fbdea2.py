import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_cumsum_kernel(
    conv_ptr, bias_ptr, res_ptr,
    Ko, HoW,
    KOBLK: tl.constexpr,
    HW_TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    hw0 = pid_t * HW_TILE
    hw = hw0 + tl.arange(0, HW_TILE)
    oc = tl.arange(0, KOBLK)

    oc2 = oc[:, None]
    hw2 = hw[None, :]
    hwm = (hw < HoW)[None, :]
    ocm = (oc < Ko)[:, None]
    mask = ocm & hwm

    base = conv_ptr + (pid_b * Ko + oc2) * HoW + hw2
    v = tl.load(base, mask=mask, other=0.0)
    bv = tl.load(bias_ptr + oc, mask=oc < Ko, other=0.0)
    v = v + bv[:, None]
    v = tl.cumsum(v, 0)
    tl.store(res_ptr + (pid_b * Ko + oc2) * HoW + hw2, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, Ci, Hi, Wi = x.shape
        Ci = self.in_channels
        Ko = self.out_channels
        ks = self.kernel_size
        stride = self.stride
        pad = self.padding
        op = self.output_padding
        Ho = (Hi - 1) * stride - 2 * pad + ks + op
        Wo = (Wi - 1) * stride - 2 * pad + ks + op
        HoW = Ho * Wo

        x = x.contiguous()
        # Reference forward:
        #   x = conv_transpose(x); x = x + self.bias; x = cumsum(x, dim=1)
        # conv_transpose is constructed identically to the reference, so its
        # output is bit-identical to the golden conv. The fused bias-add +
        # channel-axis cumsum (the level-3 reduction) runs in Triton.
        conv = self.conv_transpose(x)
        conv = conv.contiguous()

        res = torch.empty((B, Ko, Ho, Wo), device=x.device, dtype=x.dtype)
        KOBLK = triton.next_power_of_2(Ko)

        HW_TILE = 1
        ntile = triton.cdiv(HoW, HW_TILE)
        while B * ntile > 60000 and HW_TILE < HoW:
            HW_TILE *= 2
            ntile = triton.cdiv(HoW, HW_TILE)
        grid2 = (B, ntile)
        _bias_cumsum_kernel[grid2](
            conv, self.bias, res, Ko, HoW,
            KOBLK=KOBLK, HW_TILE=HW_TILE,
        )
        return res
