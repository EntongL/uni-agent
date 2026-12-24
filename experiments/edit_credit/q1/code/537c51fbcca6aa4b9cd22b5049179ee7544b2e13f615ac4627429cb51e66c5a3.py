import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    inp_ptr, out_ptr,
    C, H, W,
    k, s, p,
    out_h, out_w,
    L,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    rr = tl.program_id(0)
    i = rr // (k * k)
    j = rr % (k * k)
    row_off = tl.arange(0, BH)
    row = row_off * BW + tl.arange(0, BW)
    oh = row // out_w
    ow = row % out_w
    m = row < L
    py = (oh * s - p) + i
    px = (ow * s - p) + j
    valid = m & (py >= 0) & (py < H) & (px >= 0) & (px < W)
    safe = tl.where(valid, (py * W + px), 0)
    for c in range(0, C):
        v = tl.load(inp_ptr + (c * H + safe), mask=valid, other=0.0)
        tl.store(out_ptr + (rr * C + c) * L + row, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        inp = input_tensor.contiguous()
        B, C, H, W = inp.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        out_h = (H + 2 * p - k) // s + 1
        out_w = (W + 2 * p - k) // s + 1
        L = out_h * out_w
        R = C * k * k
        windows = torch.empty((B, R, L), dtype=inp.dtype, device=inp.device)
        grid = (R,)
        _unfold_kernel[grid](
            inp, windows,
            C, H, W,
            k, s, p,
            out_h, out_w,
            L,
            BH=out_h, BW=out_w,
        )
        return [windows]
