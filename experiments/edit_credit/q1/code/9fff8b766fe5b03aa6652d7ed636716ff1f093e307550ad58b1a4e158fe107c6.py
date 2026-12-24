import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr,
    indices_ptr,
    out_ptr,
    N, C, H, W,
    Lw,
    K: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
):
    # one program handles one (n, c)
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Load K*K different gather indices for this (n, c)
    j = tl.arange(0, K * K)
    idx_j = tl.load(indices_ptr + n * (C * K * K) + c * K * K + j)

    # For each of the K*K positions:
    #   r = j // K, s = j % K
    #   out_w = idx_j % Lw, out_h = idx_j // Lw
    #   h = out_h * D - P + r * D
    #   w = out_w * D - P + s * D
    out_w = idx_j % Lw
    out_h = idx_j // Lw
    r = j // K
    s = j % K
    sh = out_h * D - P + r * D
    sw = out_w * D - P + s * D

    # valid mask for padding region
    mask = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    # x layout: [N, C, H, W]; element (n,c,h,w) at ((n*C + c)*H + h)*W + w
    base = (n * C + c) * H * W
    vals = tl.load(x_ptr + base + sh * W + sw, mask=mask, other=0.0)

    # store: out[n, c*K*K + j, 0]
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

        out = torch.empty((N, C * K * K, 1), device=x.device, dtype=x.dtype)

        grid = (N, C, 1)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W,
            Lw,
            K=K, D=D, P=P,
            num_warps=1,
        )
        return out
