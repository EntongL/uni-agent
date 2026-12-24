import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, Cin, Cout, H, W, KH, KW,
    pad_h, pad_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    oh_per_block = tl.cdiv(H, BLOCK_H)
    ow_per_block = tl.cdiv(W, BLOCK_W)
    blocks_per_oc = oh_per_block * ow_per_block
    n = pid // (Cout * blocks_per_oc)
    rem = pid % (Cout * blocks_per_oc)
    oc = rem // blocks_per_oc
    rem2 = rem % blocks_per_oc
    ob = rem2 // ow_per_block
    wb = rem2 % ow_per_block

    oh0 = ob * BLOCK_H
    ow0 = wb * BLOCK_W

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)
    oh_mask = oh < H
    ow_mask = ow < W
    out_mask = oh_mask[:, None] & ow_mask[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for ic in range(Cin):
        for kh in range(KH):
            for kw in range(KW):
                ih = oh + kh - pad_h
                iw = ow + kw - pad_w
                ih_mask = (ih >= 0) & (ih < H)
                iw_mask = (iw >= 0) & (iw < W)
                x_mask = ih_mask[:, None] & iw_mask[None, :]
                xv = tl.load(x_ptr + ((n * Cin + ic) * H + ih)[:, None] * W + iw[None, :],
                             mask=x_mask, other=1.0)
                xv = tl.log(xv)
                wv = tl.load(w_ptr + (oc * Cin + ic) * KH * KW + kh * KW + kw)
                acc += xv * wv

    bias = tl.load(b_ptr + oc)
    acc += bias

    # Round to bfloat16 then back to float32 to match NPU precision
    acc = acc.to(tl.bfloat16).to(tl.float32)

    tl.store(out_ptr + (n * Cout + oc) * H * W + oh[:, None] * W + ow[None, :],
             acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        n, cin, h, w = x.shape
        kh, kw = self.conv2d.kernel_size
        ph, pw = self.conv2d.padding
        out_h = (h + 2 * ph - kh) // self.conv2d.stride[0] + 1
        out_w = (w + 2 * pw - kw) // self.conv2d.stride[1] + 1
        out = torch.empty((n, self.conv2d.out_channels, out_h, out_w),
                          dtype=x.dtype, device=x.device)

        weight = self.conv2d.weight
        bias_t = self.conv2d.bias

        BLOCK_H = 32
        BLOCK_W = 64
        oh_blocks = (out_h + BLOCK_H - 1) // BLOCK_H
        ow_blocks = (out_w + BLOCK_W - 1) // BLOCK_W
        grid = (n * self.conv2d.out_channels * oh_blocks * ow_blocks,)
        _log_conv2d_kernel[grid](
            x, weight, bias_t, out,
            n, cin, self.conv2d.out_channels, out_h, out_w, kh, kw,
            ph, pw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
