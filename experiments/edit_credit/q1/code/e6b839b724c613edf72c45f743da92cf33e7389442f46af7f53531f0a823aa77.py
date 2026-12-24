import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    Cin, Cout, H, W, KH, KW,
    pad_h, pad_w,
    N, OH_BLOCKS,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_blocks = N * Cout * OH_BLOCKS

    for block_idx in range(pid, total_blocks, num_progs):
        n = block_idx // (Cout * OH_BLOCKS)
        rem = block_idx % (Cout * OH_BLOCKS)
        oc = rem // OH_BLOCKS
        ob = rem % OH_BLOCKS

        oh0 = ob * BLOCK_H
        oh = oh0 + tl.arange(0, BLOCK_H)
        oh_mask = oh < H
        ow = tl.arange(0, BLOCK_W)
        ow_mask = ow < W
        out_mask = oh_mask[:, None] & ow_mask[None, :]

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

        for kh in range(KH):
            ih = oh + kh - pad_h
            ih_mask = (ih >= 0) & (ih < H)
            for ic in range(Cin):
                base = x_ptr + ((n * Cin + ic) * H + ih)[:, None] * W
                for kw in range(KW):
                    iw = ow + kw - pad_w
                    iw_mask = (iw >= 0) & (iw < W)
                    xv = tl.load(base + iw[None, :],
                                 mask=ih_mask[:, None] & iw_mask[None, :], other=0.0)
                    xv = tl.log(xv + 1e-30)
                    wv = tl.load(w_ptr + (oc * Cin + ic) * KH * KW + kh * KW + kw)
                    acc += xv * wv

        bias = tl.load(b_ptr + oc)
        acc += bias

        tl.store(
            out_ptr + (n * Cout + oc) * H * W + oh[:, None] * W + ow[None, :],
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

        BLOCK_H = 16
        BLOCK_W = 512
        oh_blocks = (out_h + BLOCK_H - 1) // BLOCK_H
        grid = (256,)
        _log_conv2d_kernel[grid](
            x, self.conv2d.weight, self.conv2d.bias, out,
            cin, self.conv2d.out_channels, out_h, out_w, kh, kw,
            ph, pw, n, oh_blocks,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
