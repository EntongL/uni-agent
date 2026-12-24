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
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = X + n * (C * H * W) + c * (H * W)
    ybase = Y + n * (C * H_OUT * W_OUT) + c * (H_OUT * W_OUT)

    hi = tl.arange(0, BLOCK_H)
    wi = tl.arange(0, BLOCK_W)
    # local window offsets (4x4) -> spatially unique, so broadcastable
    lo = tl.arange(0, 4)

    h_out = 0
    while h_out < H_OUT:
        w_out = 0
        while w_out < W_OUT:
            # global window coords for the 4x4 region (h0 in {4h_out, 4h_out+1,2,3})
            gh = (4 * h_out + lo)[:, None] + hi[None, :]
            gw = (4 * w_out + lo)[:, None] + wi[None, :]
            valid = (gh < H)[:, None] & (gw < W)[:, None]
            idx = gh * W + gw
            vals = tl.load(base + idx, mask=valid, other=float('-inf'))
            m = tl.max(vals)
            eq = vals == m
            s = tl.sum(tl.where(eq, 1.0, 0.0))
            out = tl.sum(vals * eq) / s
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
