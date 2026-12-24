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
    L,
    K: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
):
    # one program handles one (n, c)
    n = tl.program_id(0)
    c = tl.program_id(1)

    # gather index for this (n, c): indices[n, c, 0]
    idx = tl.load(indices_ptr + n * (C * K * K) + c * K * K)

    # column -> (out_h, out_w)
    out_w = idx % L
    out_h = idx // L

    # base source coords (with padding)
    src_h0 = out_h * D - P
    src_w0 = out_w * D - P

    # load K x K window of x[n, c]
    r = tl.arange(0, K)
    s = tl.arange(0, K)
    sh = src_h0 + r * D
    sw = src_w0 + s * D
    # valid mask for padding region
    mask_h = (sh >= 0) & (sh < H)
    mask_w = (sw >= 0) & (sw < W)
    mask = mask_h[:, None] & mask_w[None, :]

    # x layout: [N, C, H, W]; element (n,c,h,w) at ((n*C + c)*H + h)*W + w
    base = (n * C + c) * H * W
    vals = tl.load(x_ptr + base + sh[:, None] * W + sw[None, :],
                   mask=mask, other=0.0)

    # unfold row-major: for r in K: for s in K: value at r*K+s
    flat = tl.reshape(vals, (K * K,))

    # store: out[n, c*K*K + r*K+s, 0]
    tl.store(out_ptr + (n * (C * K * K) + c * K * K) + tl.arange(0, K * K),
             flat)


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
        L = (H + 2 * P - D * (K - 1)) * (W + 2 * P - D * (K - 1))

        out = torch.empty((N, C * K * K, 1), device=x.device, dtype=x.dtype)

        grid = (N, C, 1)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W,
            L,
            K=K, D=D, P=P,
            num_warps=1,
        )
        return out
