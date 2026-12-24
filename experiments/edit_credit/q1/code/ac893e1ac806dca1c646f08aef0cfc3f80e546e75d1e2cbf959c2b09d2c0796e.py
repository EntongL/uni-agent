import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, mean_ptr, out_ptr,
    batch_size, height, width, channels, mean_dim,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    # flatten: [batch, channels, height, width] -> [batch, channels*height*width]
    # mean over mean_dim (1) -> output shape [batch, 1]
    if mean_dim == 1:
        # sum over channels*height*width for this batch
        n = channels * height * width
        total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for i in range(0, n, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            mask = idx < n
            vals = tl.load(x_ptr + b * n + idx, mask=mask, other=0.0)
            total += tl.sum(vals)
        result = total / n
        tl.store(out_ptr + b, result + tl.load(mean_ptr))
    else:
        # fallback: mean over batch (dim 0) -> output shape [channels*height*width]
        n = channels * height * width
        for i in range(0, n, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            mask = idx < n
            total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
            for bb in range(0, batch_size):
                vals = tl.load(x_ptr + bb * n + idx, mask=mask, other=0.0)
                total += vals
            result = total / batch_size
            tl.store(out_ptr + idx, result + tl.load(mean_ptr), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        n = channels * height * width
        out_shape = [batch_size, 1] if self.mean_dim == 1 else [n]
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        _flatten_mean_kernel[(1,)](
            x, self.mean, out,
            batch_size, height, width, channels, self.mean_dim,
            BLOCK=256,
        )
        return out
