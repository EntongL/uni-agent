import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    out_ptr,
    c1, c2, hw,
    n,
    BLOCK: tl.constexpr,
):
    # Single launch handles both BatchNorm2d inputs and the channel concat.
    # grid = (n, c1 + c2); each program normalizes one (sample, out_channel).
    # First-half channels (c < c1) read from x1/bn1; second half from x2/bn2.
    nn = tl.program_id(0)
    c = tl.program_id(1)

    is_first = c < c1
    cc = tl.where(is_first, c, c - c1)
    ic = tl.where(is_first, c1, c2)

    # ---- Reduction over all N samples of this channel ----
    base1 = x1_ptr + (cc * hw)
    base2 = x2_ptr + (cc * hw)
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for m in range(0, n):
        o1 = base1 + m * (ic * hw)
        o2 = base2 + m * (ic * hw)
        for off in range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            x1 = tl.load(o1 + idx, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(o2 + idx, mask=mask, other=0.0).to(tl.float32)
            x = tl.where(is_first, x1, x2)
            x = tl.where(mask, x, 0.0)
            acc_sum += x
            acc_sq += x * x
    total = n * hw
    s = tl.sum(acc_sum)
    sq = tl.sum(acc_sq)
    mean = s / total
    var = sq / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    w1 = tl.load(w1_ptr + cc)
    b1 = tl.load(b1_ptr + cc)
    w2 = tl.load(w2_ptr + cc)
    b2 = tl.load(b2_ptr + cc)
    w = tl.where(is_first, w1, w2)
    b = tl.where(is_first, b1, b2)

    # ---- Normalize this (sample, channel) slice and store ----
    nbase1 = x1_ptr + (nn * c1 + cc) * hw
    nbase2 = x2_ptr + (nn * c2 + cc) * hw
    out_base = out_ptr + c * hw
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        x1 = tl.load(nbase1 + idx, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(nbase2 + idx, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(is_first, x1, x2)
        y = (x - mean) * rstd * w + b
        tl.store(out_base + idx, y.to(out_base.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        b, c1, h, w = x1.shape
        c2 = x2.shape[1]
        out_channels = c1 + c2
        hw = h * w
        dev = x1.device

        out = torch.empty((b, out_channels, h, w), device=dev, dtype=x1.dtype)

        _bn_cat_kernel[(b, out_channels)](
            x1, x2,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            out,
            c1, c2, hw,
            b,
            BLOCK=256,
        )

        return out
