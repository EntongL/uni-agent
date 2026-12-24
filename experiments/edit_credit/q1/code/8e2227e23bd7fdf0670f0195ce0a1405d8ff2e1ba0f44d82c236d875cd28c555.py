import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(x_ptr, out_ptr,
                   N, C, H, W,
                   k, stride, padding,
                   L, L2,
                   BLOCK: tl.constexpr):
    # Each program handles a tile of output columns for one (n, c, oy, ox).
    # out layout: [N, C*k*k, L] contiguous.
    # For column index l = (oy * Wout + ox):
    #   out[n, c*k*k + ky*k + kx, l] = x[n, c, oy*stride - padding + ky, ox*stride - padding + kx]
    pid = tl.program_id(0)

    # total receptive positions = N * C * Hout * Wout
    # we iterate over flat index i in [0, N*C*Hout*Wout)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * L2  # L2 = Hout*Wout

    # decompose i -> n, c, p (p in [0, L2)); p -> oy, ox
    # i = n*(C*L2) + c*L2 + p
    n = i // (C * L2)
    rem = i % (C * L2)
    c = rem // L2
    p = rem % L2
    # L2 = Hout*Wout, p = oy*Wout + ox  (Wout = L? careful: L passed is Wout? )
    # We pass L = Wout (number of output columns per row), L2 = Hout*Wout.
    oy = p // L
    ox = p % L

    base_h = oy * stride - padding
    base_w = ox * stride - padding

    mask = i < total
    # loop over ky, kx
    for ky in tl.static_range(k):
        hh = base_h + ky
        inb_h = (hh >= 0) & (hh < H)
        for kx in tl.static_range(k):
            ww = base_w + kx
            inb_w = (ww >= 0) & (ww < W)
            val = tl.load(x_ptr + n * (C * H * W) + c * (H * W) + hh * W + ww,
                          mask=mask & inb_h & inb_w, other=0.0)
            ch = c * (k * k) + ky * k + kx
            # out[n, ch, l] where l = p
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
        _unfold_kernel[grid](input_tensor, out, N, C, H, W, k, s, pad,
                             Wout, L2, BLOCK=BLOCK)
        return out
