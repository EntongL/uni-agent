import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    repeat_times,
    BLOCK: tl.constexpr,
):
    # out shape: (N, C*repeat_times, H, W)
    # out[n, c*repeat_times + r, h, w] = x[n, c, h, w]
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw = tl.program_id(2)
    hw_total = H * W
    if hw >= hw_total:
        return
    # load x[n, c, hw]
    val = tl.load(x_ptr + (n * C + c) * hw_total + hw)
    for r in range(repeat_times):
        tl.store(out_ptr + (n * (C * repeat_times) + c * repeat_times + r) * hw_total + hw, val)


@triton.jit
def _adaptive_avg_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # x shape: (N, C, H, W); out shape: (N, C, out_h, out_w)
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)
    # input region for this output cell
    in_h_start = (oh * H) // out_h
    in_h_end = ((oh + 1) * H) // out_h
    in_w_start = (ow * W) // out_w
    in_w_end = ((ow + 1) * W) // out_w
    total = 0.0
    count = 0
    for h in range(in_h_start, in_h_end):
        for w in range(in_w_start, in_w_end):
            total += tl.load(x_ptr + (n * C + c) * H * W + h * W + w)
            count += 1
    tl.store(out_ptr + (n * C + c) * out_h * out_w + oh * out_w + ow, total / count)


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
        grid1 = (N, C, H * W)
        _repeat_interleave_kernel[grid1](
            x, mid, N, C, H, W, rt, BLOCK=1,
        )
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        grid2 = (N, C, out_h, out_w)
        _adaptive_avg_pool2d_kernel[grid2](
            mid, out, N, C, H, W, out_h, out_w, BLOCK=1,
        )
        return out
