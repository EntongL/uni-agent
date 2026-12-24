import torch
import triton
import triton.language as tl


@triton.jit
def _max_avg_pool_fused_kernel(X, Y,
                               C, H, W,
                               H_OUT, W_OUT,
                               BLOCK_H: tl.constexpr,
                               BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) and tiles over (H_OUT, W_OUT).
    # Fused op per output element:
    #   m = max over the 2x2 maxpool of a 4x4 input region
    #   out = mean of the elements of that region equal to m
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = X + n * (C * H * W) + c * (H * W)
    ybase = Y + n * (C * H_OUT * W_OUT) + c * (H_OUT * W_OUT)

    # 2D output-element tile bases
    oh = tl.arange(0, BLOCK_H)[:, None]
    ow = tl.arange(0, BLOCK_W)[None, :]

    h_out = 0
    while h_out < H_OUT:
        w_out = 0
        while w_out < W_OUT:
            # full 4x4 window tile, flat: index = (i//4 + hi) * W + (i%4 + wi)
            lo = tl.arange(0, 16)
            li = lo // 4
            lj = lo % 4
            gh = (4 * h_out + li) + oh
            gw = (4 * w_out + lj) + ow
            valid = (gh < H) & (gw < W)
            vals = tl.load(base + gh * W + gw, mask=valid, other=float('-inf'))
            m = tl.max(vals)
            eq = vals == m
            s = tl.sum(tl.where(eq, 1.0, 0.0))
            acc = tl.sum(vals * eq)
            out = acc / s
            tl.store(ybase + h_out * W_OUT + w_out, out)
            w_out += 1
        h_out += 1


def _max_avg_pool_fused(x):
    n, c, h, w = x.shape
    h_out = (h // 2) // 2
    w_out = (w // 2) // 2
    y = torch.empty((n, c, h_out, w_out), device=x.device, dtype=x.dtype)
    BLOCK_H = triton.next_power_of_2(h_out)
    BLOCK_W = triton.next_power_of_2(w_out)
    _max_avg_pool_fused_kernel[(n, c)](x, y, c, h, w, h_out, w_out,
                                        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _max_avg_pool_fused(x)
