import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    B, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Reference semantics (NPU): reduce the (C, H, W) volume per batch to a
    # scalar (mean over all non-batch dims), then add the `mean` parameter.
    # Output shape: (B,).
    b = tl.program_id(0)
    pid = tl.program_id(1)
    nprog = tl.num_programs(1)

    base = x_ptr + b * (C * H * W)
    total = C * H * W

    acc = tl.zeros([BLOCK_SIZE], dtype=x_ptr.element_ty)
    for start in range(pid * BLOCK_SIZE, total, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        acc += tl.load(base + offs, mask=mask)

    mean_val = tl.sum(acc, axis=0) / total
    mean_scalar = tl.load(mean_ptr)
    result = mean_val + mean_scalar

    if pid == 0:
        tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        total = C * H * W
        BLOCK_SIZE = 1024
        nprog = min(256, triton.cdiv(total, BLOCK_SIZE))
        grid = (B, nprog)
        _flatten_mean_kernel[grid](
            x,
            self.mean,
            out,
            B, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
