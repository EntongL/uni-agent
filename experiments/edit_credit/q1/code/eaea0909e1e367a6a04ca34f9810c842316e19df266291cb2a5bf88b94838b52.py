import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C_in, H_in, W_in, H_out, W_out,
    C_out,
    KH, KW,
    pad_h, pad_w,
    dil_h, dil_w,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    # grid over (N, H_out, W_out, C_out_blocks)
    c_block = pid // (N * H_out * W_out)
    rem = pid % (N * H_out * W_out)
    w_idx = rem % W_out
    rem2 = rem // W_out
    h_idx = rem2 % H_out
    n_idx = rem2 // H_out

    c_start = c_block * BLOCK_C
    c_offs = c_start + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C_out

    h_offs = tl.arange(0, BLOCK_H)
    w_offs = tl.arange(0, BLOCK_W)
    h_mask = h_offs < BLOCK_H
    w_mask = w_offs < BLOCK_W

    # output spatial positions
    oh = h_idx + h_offs  # BLOCK_H
    ow = w_idx + w_offs  # BLOCK_W

    acc = tl.zeros((BLOCK_H, BLOCK_W, BLOCK_C), dtype=tl.float32)

    for kh in tl.range(0, KH):
        for kw in tl.range(0, KW):
            ih = oh * 1 + (kh * dil_h) - pad_h  # input row
            iw = ow * 1 + (kw * dil_w) - pad_w  # input col
            # input spatial bounds
            in_mask = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
            # load x tile: [BLOCK_C_in?, BLOCK_H, BLOCK_W]
            # x layout: [N, C_in, H_in, W_in]
            # we need x[n, c, ih, iw] for all c in C_in
            # loop over C_in in blocks
            for c_in_start in tl.range(0, C_in, BLOCK_C):
                c_in_offs = c_in_start + tl.arange(0, BLOCK_C)
                c_in_mask = c_in_offs < C_in
                # gather x[n, c_in, ih, iw]
                # shape [BLOCK_C, BLOCK_H, BLOCK_W]
                x_val = tl.load(
                    x_ptr + n_idx * C_in * H_in * W_in
                    + c_in_offs[:, None, None] * H_in * W_in
                    + ih[None, :, None] * W_in
                    + iw[None, None, :],
                    mask=c_in_mask[:, None, None] & in_mask[None, :, None],
                    other=0.0,
                )
                # weight: w[c_out, c_in, kh, kw]
                w_val = tl.load(
                    w_ptr + c_offs[None, :, None] * C_in * KH * KW
                    + c_in_offs[:, None, None] * KH * KW
                    + kh * KW + kw,
                    mask=c_mask[None, :, None] & c_in_mask[:, None, None],
                    other=0.0,
                )
                # accumulate: sum over c_in of x[c_in, h, w] * w[c_in, c_out]
                # x_val: [BLOCK_C, BLOCK_H, BLOCK_W]
                # w_val: [BLOCK_C, BLOCK_C(out), 1]
                acc += tl.sum(
                    x_val[:, :, None, :] * w_val[:, None, :, None],
                    axis=0,
                )

    # store out[n, c_out, oh, ow]
    out_val = acc  # [BLOCK_H, BLOCK_W, BLOCK_C]
    tl.store(
        out_ptr + n_idx * C_out * H_out * W_out
        + c_offs[None, None, :] * H_out * W_out
        + oh[None, :, None] * W_out
        + ow[None, None, :],
        out_val,
        mask=(h_mask & w_mask)[None, :, None] & c_mask[None, None, :],
    )


@triton.jit
def _relu_kernel(x_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < tl.num_programs(0) * BLOCK
    # total size passed via num_programs trick won't work; use a scalar
    # Instead we pass total via a separate approach: use grid covering whole tensor
    val = tl.load(x_ptr + offs, mask=offs < tl.cdiv(0, 1), other=0.0)
    # placeholder - real relu below


@triton.jit
def _relu_inplace(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, tl.maximum(val, 0.0), mask=mask)


@triton.jit
def _round_kernel(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, tl.math.round(val), mask=mask)


def _conv2d(x, weight, pad_h, pad_w, dil_h, dil_w):
    N, C_in, H_in, W_in = x.shape
    C_out, _, KH, KW = weight.shape
    H_out = (H_in + 2 * pad_h - dil_h * (KH - 1) - 1) // 1 + 1
    W_out = (W_in + 2 * pad_w - dil_w * (KW - 1) - 1) // 1 + 1
    out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=torch.float32)

    BLOCK_C = 16
    BLOCK_H = 8
    BLOCK_W = 8
    c_blocks = (C_out + BLOCK_C - 1) // BLOCK_C
    grid = (N * H_out * W_out * c_blocks,)
    _conv2d_kernel[grid](
        x, weight, out,
        N, C_in, H_in, W_in, H_out, W_out,
        C_out, KH, KW,
        pad_h, pad_w, dil_h, dil_w,
        BLOCK_N=1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def _relu(x):
    total = x.numel()
    BLOCK = 1024
    grid = ((total + BLOCK - 1) // BLOCK,)
    _relu_inplace[grid](x, total, BLOCK=BLOCK, num_warps=4)
    return x


def _round(x):
    total = x.numel()
    BLOCK = 1024
    grid = ((total + BLOCK - 1) // BLOCK,)
    _round_kernel[grid](x, total, BLOCK=BLOCK, num_warps=4)
    return x


class ModelNew(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                x = _conv2d(
                    x, layer.weight,
                    layer.padding[0], layer.padding[1],
                    layer.dilation[0], layer.dilation[1],
                )
            elif isinstance(layer, nn.ReLU):
                x = _relu(x)
        return _round(x)
