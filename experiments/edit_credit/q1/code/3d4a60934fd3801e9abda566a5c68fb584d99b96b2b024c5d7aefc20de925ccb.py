import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    batch, channels, height, width, mean_dim,
    BLK: tl.constexpr,
):
    b = tl.program_id(0)
    # x layout: [batch, channels, height, width]
    # flatten -> [batch, channels * height * width]
    # mean over mean_dim
    flat_len = channels * height * width
    if mean_dim == 0:
        # mean over batch -> out shape [flat_len]
        acc = tl.zeros([BLK], dtype=x_ptr.dtype.element_ty)
        count = 0
        for off in range(0, flat_len, BLK):
            idx = off + tl.arange(0, BLK)
            mask = idx < flat_len
            vals = tl.zeros([BLK], dtype=x_ptr.dtype.element_ty)
            for bi in range(batch):
                base = bi * flat_len + idx
                v = tl.load(x_ptr + base, mask=mask, other=0)
                vals += v
            n = tl.where(mask, 1, 0)
            acc = vals / batch
            tl.store(out_ptr + idx, acc, mask=mask)
    else:
        # mean over flattened dim (mean_dim == 1) -> out shape [batch]
        s = tl.zeros([BLK], dtype=x_ptr.dtype.element_ty)
        cnt = tl.zeros([BLK], dtype=x_ptr.dtype.element_ty)
        for off in range(0, flat_len, BLK):
            idx = off + tl.arange(0, BLK)
            mask = idx < flat_len
            v = tl.load(x_ptr + b * flat_len + idx, mask=mask, other=0)
            s += tl.sum(v)
            cnt += tl.sum(tl.where(mask, 1, 0).to(v.dtype))
        m = tl.sum(s) / cnt
        m = m + tl.load(mean_ptr)
        tl.store(out_ptr + b, m)


def _launch(x, mean, mean_dim):
    batch, channels, height, width = x.shape
    flat_len = channels * height * width
    if mean_dim == 0:
        out_shape = [flat_len]
    else:
        out_shape = [batch]
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    BLK = 128
    if mean_dim == 0:
        grid = (1,)
    else:
        grid = (batch,)
    _flatten_mean_kernel[grid](
        x, out, mean,
        batch, channels, height, width, mean_dim,
        BLK=BLK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        return _launch(x, self.mean, self.mean_dim)
