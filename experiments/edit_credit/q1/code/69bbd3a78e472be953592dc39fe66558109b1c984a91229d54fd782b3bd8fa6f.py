import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    flat_len, mean_dim,
    BLK: tl.constexpr,
):
    if mean_dim == 0:
        # mean over batch -> out shape [flat_len]
        b = tl.num_programs(0)
        for off in range(0, flat_len, BLK):
            idx = off + tl.arange(0, BLK)
            mask = idx < flat_len
            acc = tl.zeros([BLK], dtype=x_ptr.dtype.element_ty)
            for bi in range(b):
                acc += tl.load(x_ptr + bi * flat_len + idx, mask=mask, other=0)
            tl.store(out_ptr + idx, acc / b, mask=mask)
    else:
        # mean over flattened dim (mean_dim == 1) -> out shape [batch]
        p = tl.program_id(0)
        s = 0.0
        for off in range(0, flat_len, BLK):
            idx = off + tl.arange(0, BLK)
            mask = idx < flat_len
            v = tl.load(x_ptr + p * flat_len + idx, mask=mask, other=0)
            s += tl.sum(v)
        m = s / flat_len + tl.load(mean_ptr)
        tl.store(out_ptr + p, m)


def _launch(x, mean, mean_dim):
    batch, channels, height, width = x.shape
    flat_len = channels * height * width
    if mean_dim == 0:
        out_shape = [flat_len]
        grid = (batch,)
    else:
        out_shape = [batch]
        grid = (batch,)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    _flatten_mean_kernel[grid](
        x, out, mean, flat_len, mean_dim,
        BLK=256,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        return _launch(x, self.mean, self.mean_dim)
