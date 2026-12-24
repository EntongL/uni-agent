import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan2num_kernel(X, Out,
                        C, H, W,
                        BLOCK_W: tl.constexpr):
    # Each program owns one (b, h) row of length W; programs loop over rows
    # with a fixed grid (grid <= 256) to stay within the backend coreDim limit.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total_rows = H * W  # (b,h) rows, w flattened into the W vector
    w0 = 0
    for row in range(pid, total_rows, nprog):
        b = row // W
        w0 = row % W
        base = b * C * H * W + w0
        offs = tl.arange(0, BLOCK_W)
        mask = offs < W

        acc = tl.zeros((BLOCK_W,), dtype=X.dtype.element_ty)
        for c in range(C):
            ptr = X + base + c * W + offs
            x = tl.load(ptr, mask=mask, other=0.0)
            acc += x

        # nan_to_num: nan -> 0, +inf -> +max, -inf -> -max
        # finite(x) == (x * x != +inf)
        fmax = 3.4028234663852886e38
        finite = acc * acc != fmax
        pos_inf = (acc > 0) & ~finite
        neg_inf = (acc < 0) & ~finite
        acc = tl.where(pos_inf, fmax, acc)
        acc = tl.where(neg_inf, -fmax, acc)
        acc = tl.where(finite | pos_inf | neg_inf, acc, 0.0)

        out_offs = b * W + w0 + offs
        tl.store(Out + out_offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, W), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        _sum_nan2num_kernel[(256,)](
            x, out, C, H, W,
            BLOCK_W=BLOCK_W,
        )
        return out
