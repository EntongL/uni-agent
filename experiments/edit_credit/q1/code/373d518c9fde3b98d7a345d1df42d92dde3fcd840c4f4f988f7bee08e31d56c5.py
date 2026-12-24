import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        xv = tl.load(x_ptr + idx, mask=mask, other=1.0)
        tl.store(out_ptr + idx, tl.log(xv), mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, Cin, Cout, H, W, KH, KW,
    pad_h, pad_w,
    TOTAL_BLOCKS,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    oh_per_block = tl.cdiv(H, BLOCK_H)
    ow_per_block = tl.cdiv(W, BLOCK_W)
    blocks_per_oc = oh_per_block * ow_per_block

    for block_idx in range(pid, TOTAL_BLOCKS, num_progs):
        n = block_idx // (Cout * blocks_per_oc)
        rem = block_idx % (Cout * blocks_per_oc)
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
                                 mask=x_mask, other=0.0)
                    wv = tl.load(w_ptr + (oc * Cin + ic) * KH * KW + kh * KW + kw)
                    acc += xv * wv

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

        # Step 1: compute log(x) into a temp buffer
        log_x = torch.empty_like(x)
        total_elems = x.numel()
        LOG_BLOCK = 4096
        log_grid = (256,)
        _log_kernel[log_grid](x, log_x, total_elems, BLOCK=LOG_BLOCK)

        # Step 2: conv2d on log_x
        weight = self.conv2d.weight
        bias_t = self.conv2d.bias

        BLOCK_H = 16
        BLOCK_W = 16
        oh_blocks = (out_h + BLOCK_H - 1) // BLOCK_H
        ow_blocks = (out_w + BLOCK_W - 1) // BLOCK_W
        total_blocks = n * self.conv2d.out_channels * oh_blocks * ow_blocks
        grid = (256,)
        _conv2d_kernel[grid](
            log_x, weight, bias_t, out,
            n, cin, self.conv2d.out_channels, out_h, out_w, kh, kw,
            ph, pw, total_blocks,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
