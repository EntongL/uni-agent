import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(
    x_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    idx = pid * BLOCK
    while idx < numel:
        offs = idx + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=1.0)
        tl.store(out_ptr + offs, tl.log(x), mask=mask)
        idx += num_progs * BLOCK


@triton.jit
def _conv2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C_in, H_in, W_in, H_out, W_out,
    C_out, kH, kW,
    pad_h, pad_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    total_tiles = tl.cdiv(H_out, BLOCK_H) * tl.cdiv(W_out, BLOCK_W)
    planes = N * C_out

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    tile_idx = pid
    while tile_idx < planes * total_tiles:
        plane = tile_idx // total_tiles
        rem = tile_idx % total_tiles
        n = plane // C_out
        oc = plane % C_out
        tiles_w = tl.cdiv(W_out, BLOCK_W)
        tile_h = rem // tiles_w
        tile_w = rem % tiles_w

        oh0 = tile_h * BLOCK_H
        ow0 = tile_w * BLOCK_W

        rows = oh0 + tl.arange(0, BLOCK_H)
        cols = ow0 + tl.arange(0, BLOCK_W)
        row_valid = rows < H_out
        col_valid = cols < W_out

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for ic in range(C_in):
            for kh in range(kH):
                for kw in range(kW):
                    ih = oh0 - pad_h + kh + tl.arange(0, BLOCK_H)
                    iw = ow0 - pad_w + kw + tl.arange(0, BLOCK_W)
                    rmask = (ih >= 0) & (ih < H_in)
                    cmask = (iw >= 0) & (iw < W_in)
                    mask = rmask[:, None] & cmask[None, :]
                    base = x_ptr + n * C_in * H_in * W_in + ic * H_in * W_in
                    x_tile = tl.load(base + ih[:, None] * W_in + iw[None, :],
                                     mask=mask, other=0.0)
                    w_val = tl.load(weight_ptr + oc * C_in * kH * kW + ic * kH * kW + kh * kW + kw)
                    acc += x_tile * w_val
        bias = tl.load(bias_ptr + oc)
        acc += bias

        out_base = out_ptr + n * C_out * H_out * W_out + oc * H_out * W_out
        tl.store(out_base + rows[:, None] * W_out + cols[None, :], acc,
                 mask=row_valid[:, None] & col_valid[None, :])

        tile_idx += num_progs


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kH = kernel_size[0]
            self.kW = kernel_size[1]
        else:
            self.kH = kernel_size
            self.kW = kernel_size
        self.stride = stride
        if isinstance(padding, (tuple, list)):
            self.pad_h = padding[0]
            self.pad_w = padding[1]
        else:
            self.pad_h = padding
            self.pad_w = padding
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        H_out = (H_in + 2 * self.pad_h - self.kH) // self.stride + 1
        W_out = (W_in + 2 * self.pad_w - self.kW) // self.stride + 1
        numel = x.numel()
        x_log = torch.empty_like(x)
        _log_kernel[(256,)](x, x_log, numel, BLOCK=1024)
        out = torch.empty((N, self.out_channels, H_out, W_out), dtype=torch.float32, device=x.device)
        _conv2d_kernel[(256,)](
            x_log, self.conv2d.weight, self.conv2d.bias, out,
            N, C_in, H_in, W_in, H_out, W_out,
            self.out_channels, self.kH, self.kW,
            self.pad_h, self.pad_w,
            BLOCK_H=16, BLOCK_W=16,
        )
        return out
