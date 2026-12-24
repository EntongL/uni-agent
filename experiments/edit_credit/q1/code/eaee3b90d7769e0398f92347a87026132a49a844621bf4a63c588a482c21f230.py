import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan2num_kernel(X, Out,
                        C, H, W,
                        BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    r = pid % (H * W)
    h = r // W
    w0 = r % W

    base = b * C * H * W + h * W + w0
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W

    acc = tl.zeros((BLOCK_W,), dtype=X.dtype.element_ty)
    for c in tl.static_range(C):
        ptr = X + base + c * H * W + offs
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
    # remaining non-finite entries are NaN -> 0
    acc = tl.where(finite | pos_inf | neg_inf, acc, 0.0)

    out_offs = b * H * W + h * W + w0 + offs
    tl.store(Out + out_offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        _sum_nan2num_kernel[(B * H * W,)](
            x, out, C, H, W,
            BLOCK_W=BLOCK_W,
        )
        return out
