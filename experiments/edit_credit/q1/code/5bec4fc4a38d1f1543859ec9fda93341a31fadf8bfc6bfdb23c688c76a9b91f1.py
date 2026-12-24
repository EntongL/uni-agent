import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, indices_ptr, out_ptr,
    N, C, H, W,
    Lw,
    K: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
):
    # grid: (N, C*K*K)
    n = tl.program_id(0)
    c = tl.program_id(1)
    # indices has shape [N, C*K*K, 1]; gather column j (kh*K+kw) for channel c
    j = tl.arange(0, K * K)
    idx_j = tl.load(indices_ptr + n * (C * K * K) + c * K * K + j)
    # unfold column index -> output (row, col) using spatial width Lw
    out_w = idx_j % Lw
    out_h = idx_j // Lw
    r = j // K
    s = j % K
    # input spatial coordinate (zero-padded region)
    sh = out_h * D - P + r * D
    sw = out_w * D - P + s * D
    mask = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
    base = (n * C + c) * H * W
    vals = tl.load(x_ptr + base + sh * W + sw, mask=mask, other=0.0)
    tl.store(out_ptr + (n * (C * K * K) + c * K * K) + j, vals)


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
        K = self.kernel_size
        D = self.dilation
        P = self.padding
        Lw = W + 2 * P - D * (K - 1)
        L = indices.shape[2]
        out = torch.empty((N, C * K * K, L), device=x.device, dtype=x.dtype)
        grid = (N, C * K * K)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W,
            Lw,
            K=K, D=D, P=P,
            num_warps=1,
        )
        return out
