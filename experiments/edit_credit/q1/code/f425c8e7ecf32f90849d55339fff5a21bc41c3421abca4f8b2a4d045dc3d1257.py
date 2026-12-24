import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C_in, H_in, W_in, H_out, W_out,
    C_out, kH, kW,
    pad_h, pad_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.44269504088896340735992468100189
    FLOOR: tl.constexpr = 1e-30
    LOG_FLOOR: tl.constexpr = -103.972089549305437945510695604912

    planes = N * C_out
    total_tiles = tl.cdiv(H_out, BLOCK_H) * tl.cdiv(W_out, BLOCK_W)
    work = planes * total_tiles
    tiles_w = tl.cdiv(W_out, BLOCK_W)

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    while pid < work:
        plane = pid // total_tiles
        rem = pid % total_tiles
        n = plane // C_out
        oc = plane % C_out
        oh0 = (rem // tiles_w) * BLOCK_H
        ow0 = (rem % tiles_w) * BLOCK_W

        rows = oh0 + tl.arange(0, BLOCK_H)
        cols = ow0 + tl.arange(0, BLOCK_W)
        row_valid = rows < H_out
        col_valid = cols < W_out
        store_mask = row_valid[:, None] & col_valid[None, :]

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for ic in range(C_in):
            base = x_ptr + n * C_in * H_in * W_in + ic * H_in * W_in
            for kh in range(kH):
                for kw in range(kW):
                    ih = oh0 - pad_h + kh + tl.arange(0, BLOCK_H)
                    iw = ow0 - pad_w + kw + tl.arange(0, BLOCK_W)
                    rmask = (ih >= 0) & (ih < H_in)
                    cmask = (iw >= 0) & (iw < W_in)
                    mask = rmask[:, None] & cmask[None, :]
                    xv = tl.load(base + ih[:, None] * W_in + iw[None, :],
                                 mask=mask, other=1.0)
                    xv = tl.maximum(xv, FLOOR)
                    lv = tl.log2(xv) * LOG2E
                    lv = tl.maximum(lv, LOG_FLOOR)
                    lv = tl.where(mask, lv, 0.0)
                    lv = tl.where(col_valid[None, :], lv, 0.0)
                    w_val = tl.load(weight_ptr + oc * C_in * kH * kW + ic * kH * kW + kh * kW + kw)
                    acc += tl.dot(lv, tl.full((BLOCK_W, 1), w_val, dtype=tl.float32),
                                  out_dtype=tl.float32)
        bias = tl.load(bias_ptr + oc)
        acc += bias
        tl.store(out_ptr + n * C_out * H_out * W_out + oc * H_out * W_out
                 + rows[:, None] * W_out + cols[None, :],
                 acc, mask=store_mask)
        pid += num_progs


class _WeightContainer(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.weight = weight
        self.bias = bias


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
        w = nn.Parameter(torch.empty(out_channels, in_channels, self.kH, self.kW))
        b = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.conv2d = _WeightContainer(w, b)

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        H_out = (H_in + 2 * self.pad_h - self.kH) // self.stride + 1
        W_out = (W_in + 2 * self.pad_w - self.kW) // self.stride + 1
        out = torch.empty((N, self.out_channels, H_out, W_out), dtype=torch.float32, device=x.device)
        _conv2d_kernel[(256,)](
            x, self.conv2d.weight, self.conv2d.bias, out,
            N, C_in, H_in, W_in, H_out, W_out,
            self.out_channels, self.kH, self.kW,
            self.pad_h, self.pad_w,
            BLOCK_H=32, BLOCK_W=32,
        )
        return out
