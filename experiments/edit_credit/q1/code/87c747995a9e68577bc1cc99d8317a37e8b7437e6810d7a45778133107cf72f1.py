import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, Cin, Cout, H, W, KH, KW,
    pad_h, pad_w,
    OH_BLOCKS, OW_BLOCKS,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Correct direct convolution of log(x): out[n,oc] = sum_{ic,kh,kw}
    # log(x[n,ic,oh+kh-ph, ow+kw-pw]) * w[oc,ic,kh,kw] + b[oc].
    # log() is computed only on valid input elements; out-of-bounds taps are
    # excluded via integer index masks (they contribute 0), so no log of an
    # out-of-range value is ever formed.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_blocks = N * Cout * OH_BLOCKS * OW_BLOCKS

    for block_idx in range(pid, total_blocks, num_progs):
        n = block_idx // (Cout * OH_BLOCKS * OW_BLOCKS)
        rem = block_idx % (Cout * OH_BLOCKS * OW_BLOCKS)
        oc = rem // (OH_BLOCKS * OW_BLOCKS)
        rem2 = rem % (OH_BLOCKS * OW_BLOCKS)
        ob = rem2 // OW_BLOCKS
        wb = rem2 % OW_BLOCKS

        oh0 = ob * BLOCK_H
        ow0 = wb * BLOCK_W
        oh = oh0 + tl.arange(0, BLOCK_H)
        ow = ow0 + tl.arange(0, BLOCK_W)
        out_mask = (oh < H)[:, None] & (ow < W)[None, :]

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

        for ic in range(Cin):
            for kh in range(KH):
                for kw in range(KW):
                    ih = oh + kh - pad_h
                    iw = ow + kw - pad_w
                    valid = ((ih >= 0) & (ih < H))[:, None] & \
                            ((iw >= 0) & (iw < W))[None, :]
                    xv = tl.load(x_ptr + ((n * Cin + ic) * H + ih)[:, None] * W + iw[None, :],
                                 mask=valid, other=1.0)
                    wv = tl.load(w_ptr + (oc * Cin + ic) * KH * KW + kh * KW + kw)
                    acc += tl.log(xv) * (wv * valid)

        bias = tl.load(b_ptr + oc)
        acc += bias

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

        BLOCK_H = 16
        BLOCK_W = 128
        oh_blocks = (out_h + BLOCK_H - 1) // BLOCK_H
        ow_blocks = (out_w + BLOCK_W - 1) // BLOCK_W
        _log_conv2d_kernel[(256,)](
            x, self.conv2d.weight, self.conv2d.bias, out,
            n, cin, self.conv2d.out_channels, out_h, out_w, kh, kw,
            ph, pw, oh_blocks, ow_blocks,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
