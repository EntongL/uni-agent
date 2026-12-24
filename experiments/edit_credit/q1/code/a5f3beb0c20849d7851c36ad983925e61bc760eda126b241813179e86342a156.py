import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, IC, OC, H, W, KH, KW,
    SH, SW, PH, PW, DH, DW,
    HOUT, WOUT,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    m_offsets = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offsets < B * HOUT * WOUT

    b_idx = m_offsets // (HOUT * WOUT)
    rem = m_offsets % (HOUT * WOUT)
    oh = rem // WOUT
    ow = rem % WOUT

    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < OC

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for ic in tl.range(0, IC):
        for i in tl.range(0, KH):
            for j in tl.range(0, KW):
                xh = oh * SH - PH + i * DH
                xw = ow * SW - PW + j * DW
                mask_hw = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W) & m_mask

                x_off = b_idx * IC * H * W + ic * H * W + xh * W + xw
                x_val = tl.load(x_ptr + x_off, mask=mask_hw, other=0.0)

                w_off = n_offsets * IC * KH * KW + ic * KH * KW + i * KW + j
                w_mask = n_mask
                w_val = tl.load(w_ptr + w_off, mask=w_mask, other=0.0)

                acc += x_val[:, None] * w_val[None, :]

    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + n_offsets, mask=n_mask, other=0.0)
        acc += bias_val[None, :]

    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)

    out_off = (b_idx[:, None] * OC + n_offsets[None, :]) * HOUT * WOUT + oh[:, None] * WOUT + ow[:, None]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + out_off, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        st = stride if isinstance(stride, tuple) else (stride, stride)
        pd = padding if isinstance(padding, tuple) else (padding, padding)
        dl = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.kernel_size = ks
        self.stride = st
        self.padding = pd
        self.dilation = dl
        self.has_bias = bias

    def forward(self, x):
        B, IC, H, W = x.shape
        OC = self.out_channels
        KH, KW = self.kernel_size
        SH, SW = self.stride
        PH, PW = self.padding
        DH, DW = self.dilation

        HOUT = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        WOUT = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        out = torch.empty((B, OC, HOUT, WOUT), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64

        M_total = B * HOUT * WOUT
        grid_m = triton.cdiv(M_total, BLOCK_M)
        grid_n = triton.cdiv(OC, BLOCK_N)

        w = self.conv2d.weight
        b = self.conv2d.bias if self.has_bias else w

        _conv2d_clamp_kernel[(grid_m, grid_n)](
            x, w, b, out,
            B, IC, OC, H, W, KH, KW,
            SH, SW, PH, PW, DH, DW,
            HOUT, WOUT,
            HAS_BIAS=self.has_bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5)
width = 256
height = 256
stride = 1
padding = (1, 2)
dilation = (1, 1)
bias = True


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width)
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]
