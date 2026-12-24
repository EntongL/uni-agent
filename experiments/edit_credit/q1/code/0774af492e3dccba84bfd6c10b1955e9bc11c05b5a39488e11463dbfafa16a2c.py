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
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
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
    BLOCK: tl.constexpr,
):
    # x shape: (N, C, H, W); out shape: (N, C, out_h, out_w)
    out_total = N * C * out_h * out_w
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, out_total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < out_total
        nc = offs // (out_h * out_w)
        idx = offs % (out_h * out_w)
        n = nc // C
        c = nc % C
        oh = idx // out_w
        ow = idx % out_w
        in_h_start = (oh * H) // out_h
        in_h_end = ((oh + 1) * H) // out_h
        in_w_start = (ow * W) // out_w
        in_w_end = ((ow + 1) * W) // out_w
        total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        count = tl.zeros([BLOCK], dtype=tl.int32)
        for h in range(in_h_start, in_h_end):
            for w in range(in_w_start, in_w_end):
                total += tl.load(x_ptr + (n * C + c) * H * W + h * W + w, mask=mask, other=0.0)
                count += 1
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
        x = x.contiguous()
        mid = torch.empty((N, C * rt, H, W), device=x.device, dtype=x.dtype)
        _repeat_interleave_kernel[(256,)](
            x, mid, N, C, H, W, rt, BLOCK=1024,
        )
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        _adaptive_avg_pool2d_kernel[(256,)](
            mid, out, N, C, H, W, out_h, out_w, BLOCK=256,
        )
        return out
