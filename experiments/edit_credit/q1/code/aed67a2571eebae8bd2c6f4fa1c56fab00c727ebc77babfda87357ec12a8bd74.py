import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, Out, width, height, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * width * height
    # load the full row as a 2D tile of shape (width, height)
    col_h = tl.arange(0, BLOCK)
    col_w = tl.arange(0, BLOCK)
    mask_w = col_w < width
    mask_h = col_h < height
    mask = mask_w[:, None] & mask_h[None, :]
    vals = tl.load(base + col_w[:, None] * height + col_h[None, :],
                   mask=mask, other=float('-inf'))
    # find top-k by repeated argmax
    total = tl.zeros((), dtype=tl.float32)
    for _ in range(k):
        m = tl.max(vals)
        # nansum: skip NaN contributions
        total += tl.where(tl.isnan(m), 0.0, m)
        idx = tl.argmax(vals, axis=0)
        # zero out the selected element along the matching axis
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
