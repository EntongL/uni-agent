import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # Flatten the input to a 1-D view and reduce the mean over all N elements,
    # then add the scalar mean parameter.  out[0] = mean(x) + mean.
    total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        total += tl.load(x_ptr + offs, mask=mask, other=0.0)
    m = tl.load(mean_ptr)
    val = tl.sum(total) / N + m
    tl.store(out_ptr, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim=1):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((1,), dtype=x.dtype, device=x.device)
        N = x.numel()
        BLOCK = 1024
        grid = (max(1, (N + BLOCK - 1) // BLOCK),)
        _flatten_mean_kernel[grid](
            x, out, self.mean,
            N,
            BLOCK=BLOCK,
        )
        return out
