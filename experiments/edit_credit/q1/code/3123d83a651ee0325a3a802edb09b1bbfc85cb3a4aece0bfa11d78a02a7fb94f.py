import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(x_ptr, out_ptr,
                   N, C, H, W,
                   stride, padding,
                   L, L2,
                   k: tl.constexpr,
                   BLOCK: tl.constexpr):
    # Each program handles a tile of receptive positions.
    # out layout: [N, C*k*k, L2] contiguous. L2 = Hout*Wout, L = Wout.
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * L2

    n = i // (C * L2)
    rem = i % (C * L2)
    c = rem // L2
    p = rem % L2
    oy = p // L
    ox = p % L

    base_h = oy * stride - padding
    base_w = ox * stride - padding

    mask = i < total
    for ky in tl.static_range(k):
        hh = base_h + ky
        inb_h = (hh >= 0) & (hh < H)
        for kx in tl.static_range(k):
            ww = base_w + kx
            inb_w = (ww >= 0) & (ww < W)
            val = tl.load(x_ptr + n * (C * H * W) + c * (H * W) + hh * W + ww,
                          mask=mask & inb_h & inb_w, other=0.0)
            ch = c * (k * k) + ky * k + kx
            tl.store(out_ptr + n * (C * k * k * L2) + ch * L2 + p, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        N, C, H, W = input_tensor.shape
        k = self.kernel_size
        s = self.stride
        pad = self.padding
        Hout = (H + 2 * pad - k) // s + 1
        Wout = (W + 2 * pad - k) // s + 1
        L2 = Hout * Wout
        out = torch.empty(N, C * k * k, L2, dtype=input_tensor.dtype,
                          device=input_tensor.device)
        total = N * C * L2
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _unfold_kernel[grid](input_tensor, out, N, C, H, W, s, pad,
                             Wout, L2, k=k, BLOCK=BLOCK)
        return out
