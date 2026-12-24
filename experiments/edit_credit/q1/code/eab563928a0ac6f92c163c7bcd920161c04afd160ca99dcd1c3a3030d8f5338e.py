import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    x_ptr,          # *fp32 input, layout (N, C, H, W) contiguous
    w_ptr,          # *fp32 LayerNorm weight (C,)
    b_ptr,          # *fp32 LayerNorm bias (C,)
    out_ptr,        # *fp32 output, layout (N, C, Hp, Wp) contiguous
    N, C, H, W, Hp, Wp,
    pl, pr, pt, pb,  # left, right, top, bottom pad
    eps,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    # pid_hw indexes over Hp * Wp in row-major: h_out = pid_hw // Wp, w_out = pid_hw % Wp
    h_out = pid_hw // Wp
    w_out = pid_hw % Wp

    c = tl.arange(0, C)

    # source (inner) coordinate for this channel
    h_src = h_out - pt
    w_src = w_out - pl

    # inner = True when the channel row is a real (non-padded) source row
    inner = (h_src >= 0) & (h_src < H) & (w_src >= 0) & (w_src < W)
    inw = tl.where(inner, w_src, 0)
    inh = tl.where(inner, h_src, 0)

    base = pid_n * (C * H * W)
    row = c * (H * W)
    x = tl.load(x_ptr + base + row + inh * W + inw)

    # mean / var over the C channels (independent of n,h_out,w_out)
    mean = tl.sum(x, 0) / C
    d = x - mean
    var = tl.sum(d * d, 0) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    # affine
    wt = tl.load(w_ptr + c)
    bt = tl.load(b_ptr + c)
    y = d * rstd * wt + bt

    # zero the padded channels
    y = tl.where(inner, y, 0.0)

    # store to output (N, C, Hp, Wp)
    obase = pid_n * (C * Hp * Wp)
    orow = c * (Hp * Wp)
    tl.store(out_ptr + obase + orow + h_out * Wp + w_out, y)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)  # (left, right, top, bottom)
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        N, C, H, W = x.shape
        pl, pr, pt, pb = self.padding
        Hp = H + pt + pb
        Wp = W + pl + pr
        out = torch.empty((N, C, Hp, Wp), device=x.device, dtype=x.dtype)

        w = self.layer_norm.weight
        b = self.layer_norm.bias
        eps = self.layer_norm.eps

        grid = (N, Hp * Wp)
        _zeropad_ln_kernel[grid](
            x, w, b, out,
            N, C, H, W, Hp, Wp,
            pl, pr, pt, pb,
            eps,
            BLOCK_N=max(C, 1),
        )
        return out
