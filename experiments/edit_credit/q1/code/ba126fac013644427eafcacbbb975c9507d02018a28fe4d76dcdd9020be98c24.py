import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_glu_kernel(x_ptr, out_ptr, C, H, W, BLOCK: tl.constexpr):
    # x: [N, C, H, W]; for each n, compute max over dim=1 (C) -> [N, 1, H, W]
    # then GLU: split last dim in half, out = first * sigmoid(second)
    n = tl.program_id(0)
    hw = tl.program_id(1)
    # hw indexes over H*W
    h = hw // W
    w = hw % W
    # max over C
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    for c0 in range(0, C, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        mask = c < C
        vals = tl.load(x_ptr + (n * C + c) * H * W + h * W + w, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals))
    # GLU on the [1, H, W] result: last dim is W, split in half
    # result shape [N, 1, H, W]; GLU splits dim=-1 (W) into two halves of W/2
    # out[..., i] = a[..., i] * sigmoid(a[..., i + W/2]) for i in [0, W/2)
    half = W // 2
    # a is the max value (scalar per (n,h,w)); GLU needs two halves of the W dim.
    # But max over C gives a single value per (n,h,w). The GLU operates on the
    # [N,1,H,W] tensor splitting W. So we need the full [H,W] plane of max values.
    # Recompute: we need max over C for all (h,w) in this plane.
    # Instead handle per (n) with a 2D tile over H,W.
    pass


@triton.jit
def _max_glu_kernel2(x_ptr, out_ptr, N, C, H, W, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # grid: (N, cdiv(H*W, BLOCK_HW))
    n = tl.program_id(0)
    hw_block = tl.program_id(1)
    hw = hw_block * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw < (H * W)
    h = hw // W
    w = hw % W
    # max over C
    m = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        cmask = c < C
        # load [BLOCK_C, BLOCK_HW]
        ptrs = x_ptr + (n * C + c)[:, None] * H * W + hw[None, :]
        mask = cmask[:, None] & hw_mask[None, :]
        vals = tl.load(ptrs, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals, axis=0))
    # Now m is [BLOCK_HW] = max over C for each (h,w). This is the [N,1,H,W] plane.
    # GLU splits W dim in half. For element at (h, w):
    # if w < W/2: out = m(h,w) * sigmoid(m(h, w + W/2))
    # if w >= W/2: not written (output has W/2 columns)
    half = W // 2
    out_w = w  # output index within W/2
    valid = hw_mask & (w < half)
    partner = tl.where(w < half, w + half, w)
    # need m at partner position: recompute max over C for partner (h, partner)
    ph = h  # same h
    pw = partner
    mp = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        cmask = c < C
        ptrs = x_ptr + (n * C + c)[:, None] * H * W + (ph * W + pw)[None, :]
        mask = cmask[:, None] & valid[None, :]
        vals = tl.load(ptrs, mask=mask, other=float('-inf'))
        mp = tl.maximum(mp, tl.max(vals, axis=0))
    result = m * tl.sigmoid(mp)
    # output shape [N, 1, H, W/2]; index = n*H*(W/2) + h*(W/2) + w
    out_idx = n * H * half + h * half + w
    tl.store(out_ptr + out_idx, result, mask=valid)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        half = W // 2
        out = torch.empty((N, 1, H, half), dtype=x.dtype, device=x.device)
        BLOCK_C = 32
        BLOCK_HW = 64
        grid = (N, triton.cdiv(H * W, BLOCK_HW))
        _max_glu_kernel2[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
