import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_pad_kernel(
    CONV_OUT, OUT,
    N, OC, OH, OW,
    PH, PW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_noc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_n = pid_noc // OC
    pid_oc = pid_noc % OC

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    # Load conv output tile
    in_h = h_start + h_off
    in_w = w_start + w_off

    mask_h = in_h < OH
    mask_w = in_w < OW
    mask2d = mask_h[:, None] & mask_w[None, :]

    in_ptrs = CONV_OUT + (pid_n * OC + pid_oc) * OH * OW + in_h[:, None] * OW + in_w[None, :]
    vals = tl.load(in_ptrs, mask=mask2d, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_vals = vals / (1.0 + tl.exp(-vals))

    # Store to padded output (offset by +1)
    out_h = in_h + 1
    out_w = in_w + 1
    out_ptrs = OUT + (pid_n * OC + pid_oc) * PH * PW + out_h[:, None] * PW + out_w[None, :]
    tl.store(out_ptrs, silu_vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.silu = nn.SiLU()
        self.pad_val = 0
        self._in_channels = in_channels
        self._out_channels = out_channels
        if isinstance(kernel_size, tuple):
            self._KH = kernel_size[0]
            self._KW = kernel_size[1]
        else:
            self._KH = kernel_size
            self._KW = kernel_size
        if isinstance(padding, tuple):
            self._pad_h = padding[0]
            self._pad_w = padding[1]
        else:
            self._pad_h = padding
            self._pad_w = padding

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self._out_channels
        KH, KW = self._KH, self._KW
        pad_h, pad_w = self._pad_h, self._pad_w

        # Use the same conv2d as reference (ensures identical numerical results)
        conv_out = self.conv2d(x)
        OH, OW = conv_out.shape[2], conv_out.shape[3]
        PH = OH + 2
        PW = OW + 2

        x_dev = x.device
        OUT = torch.zeros(N, OC, PH, PW, device=x_dev, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 64

        num_h_blocks = triton.cdiv(OH, BLOCK_H)
        num_w_blocks = triton.cdiv(OW, BLOCK_W)

        grid = (N * OC, num_h_blocks, num_w_blocks)

        _silu_pad_kernel[grid](
            conv_out, OUT,
            N, OC, OH, OW,
            PH, PW,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )

        return OUT
