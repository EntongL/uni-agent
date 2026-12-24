import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    repeat_times: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # out shape: (N, C*repeat_times, H, W)
    # out[n, c*repeat_times + r, h, w] = x[n, c, h, w]
    hw_total = H * W
    total = N * C * hw_total
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    nc = offs // hw_total
    hw = offs % hw_total
    n = nc // C
    c = nc % C
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    for r in tl.static_range(repeat_times):
        oidx = (n * (C * repeat_times) + c * repeat_times + r) * hw_total + hw
        tl.store(out_ptr + oidx, val, mask=mask)


@triton.jit
def _adaptive_avg_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    out_h, out_w,
    MAX_H: tl.constexpr,
    MAX_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x shape: (N, C, H, W); out shape: (N, C, out_h, out_w)
    out_total = N * C * out_h * out_w
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < out_total
    nc = offs // (out_h * out_w)
    idx = offs % (out_h * out_w)
    n = nc // C
    c = nc % C
    oh = idx // out_w
    ow = idx % out_w
    in_h_start = (oh * H) // out_h
    in_w_start = (ow * W) // out_w
    total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    count = tl.zeros([BLOCK], dtype=tl.int32)
    for dh in tl.static_range(MAX_H):
        for dw in tl.static_range(MAX_W):
            h = in_h_start + dh
            w = in_w_start + dw
            in_region = (h < H) & (w < W)
            elem_mask = mask & in_region
            total += tl.load(x_ptr + (n * C + c) * H * W + h * W + w,
                             mask=elem_mask, other=0.0)
            count += tl.where(elem_mask, 1, 0)
    tl.store(out_ptr + offs, total / count, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, output_size):
        super().__init__()
        self.repeat_times = repeat_times
        self.output_size = output_size

    def forward(self, x):
        N, C, H, W = x.shape
        out_h, out_w = self.output_size
        rt = self.repeat_times
        C2 = C * rt
        x = x.contiguous()
        mid = torch.empty((N, C2, H, W), device=x.device, dtype=x.dtype)
        BLOCK1 = 1024
        grid1 = (N * C * H * W + BLOCK1 - 1) // BLOCK1
        _repeat_interleave_kernel[(grid1,)](
            x, mid, N, C, H, W, rt, BLOCK=BLOCK1,
        )
        out = torch.empty((N, C2, out_h, out_w), device=x.device, dtype=x.dtype)
        max_h = (H + out_h - 1) // out_h
        max_w = (W + out_w - 1) // out_w
        BLOCK2 = 256
        grid2 = (N * C2 * out_h * out_w + BLOCK2 - 1) // BLOCK2
        _adaptive_avg_pool2d_kernel[(grid2,)](
            mid, out, N, C2, H, W, out_h, out_w,
            MAX_H=max_h, MAX_W=max_w, BLOCK=BLOCK2,
        )
        return out
