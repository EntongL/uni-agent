import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, indices_ptr, out_ptr,
    B, C, H, W,
    KH, KW,
    dilation, padding,
    M, L,
    BLOCK: tl.constexpr,
):
    # grid: (B, C*KH*KW)
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    # output col is the single gathered column L
    idx = tl.load(indices_ptr + pid_b * L + pid_c)
    out_idx = idx
    r = out_idx // M
    c = out_idx % M
    base = (pid_b * C + pid_c) * H * W
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, H * W, BLOCK):
        o = i + offs
        ok = o < H * W
        pr = r - (o // W)
        pc = c - (o % W)
        inb = ok & (pr >= 0) & (pr < H) & (pc >= 0) & (pc < W)
        val = tl.load(x_ptr + base + pr * W + pc, mask=inb, other=0.0)
        # one-hot: exactly one (o) has pr==0,pc==0
        sel = (pr == 0) & (pc == 0) & ok
        acc += tl.where(sel, val, 0.0)
    tl.store(out_ptr + pid_b * L + pid_c, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        B, C, H, W = x.shape
        K = self.kernel_size
        D = self.dilation
        P = self.padding
        M = (H + 2 * P - D * (K - 1)) * (W + 2 * P - D * (K - 1))
        L = self.unfold_shape[2]
        out = torch.empty((B, C * K * K, L), device=x.device, dtype=x.dtype)
        grid = (B, C * K * K)
        _unfold_gather_kernel[grid](
            x, indices, out,
            B, C, H, W, K, K, D, P, M, L,
            BLOCK=64,
        )
        return out
