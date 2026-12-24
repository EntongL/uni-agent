import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, idx_ptr, out_ptr,
    C, H, W, k, dilation, padding,
    NUM_C, NUM_K, L,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    N = tl.num_programs(0) // NUM_C
    n = pid // NUM_C
    oc = pid % NUM_C
    c = oc // NUM_K
    r = (oc % NUM_K) // k
    col = oc % k
    base = (n * C + c) * H * W
    for l0 in range(0, L, BLOCK_L):
        offs = l0 + tl.arange(0, BLOCK_L)
        mask = offs < L
        j = offs // W
        i = offs % W
        xi = i + padding - r * dilation
        xj = j + padding - col * dilation
        valid = mask & (xi >= 0) & (xi < H) & (xj >= 0) & (xj < W)
        val = tl.load(x_ptr + base + xi * W + xj, mask=valid, other=0.0)
        g = tl.load(idx_ptr + (n * NUM_C + oc) * L + offs, mask=mask, other=0)
        tl.store(out_ptr + (n * NUM_C + oc) * L + g, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        N, C, H, W = x.shape
        k = self.kernel_size
        d = self.dilation
        p = self.padding
        NUM_K = k * k
        NUM_C = C * NUM_K
        L = self.unfold_shape[2]
        out = torch.empty((N, NUM_C, 1), device=x.device, dtype=x.dtype)
        BLOCK_L = 256
        grid = (N * NUM_C,)
        _unfold_gather_kernel[grid](
            x, indices, out,
            C, H, W, k, d, p,
            NUM_C, NUM_K, L,
            BLOCK_L=BLOCK_L,
        )
        return out
