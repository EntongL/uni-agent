import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, Out, width, height, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * width * height
    # load the full row as a 2D tile of shape (width, height)
    col_w = tl.arange(0, BLOCK)
    col_h = tl.arange(0, BLOCK)
    mask_w = col_w < width
    mask_h = col_h < height
    mask = mask_w[:, None] & mask_h[None, :]
    vals = tl.load(base + col_w[:, None] * height + col_h[None, :],
                   mask=mask, other=float('-inf'))
    # NaN-safe selection: replace NaNs with +inf so tl.max/argmax mirror
    # torch.topk's documented "NaNs are last" ordering, then exclude the
    # chosen NaN slot from the running sum (torch.nansum skips it).
    total = tl.zeros((), dtype=tl.float32)
    for _ in range(k):
        eff = tl.where(tl.isnan(vals), float('inf'), vals)
        m = tl.max(eff)
        is_nan = tl.isinf(m) & (m > 0)
        idx = tl.argmax(eff, axis=0)
        total += tl.where(is_nan, 0.0, m)
        vals = tl.where(col_w == idx, float('-inf'), vals)
    tl.store(Out + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        width, height = x.shape[1], x.shape[2]
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        grid = (x.shape[0],)
        _topk_nansum_kernel[grid](x, out, width, height, self.k,
                                  BLOCK=128, num_warps=4)
        return out
