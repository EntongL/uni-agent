import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batch_mean_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    per_batch,
    BLOCK: tl.constexpr,
):
    # Each program computes the mean of one batch row of the flattened input.
    pid = tl.program_id(0)
    base = x_ptr + pid * per_batch
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i0 in range(0, per_batch, BLOCK):
        mask = (i0 + offs) < per_batch
        vals = tl.load(base + i0 + offs, mask=mask, other=0.0)
        acc += vals
    m = tl.sum(acc, axis=0) / per_batch
    tl.store(out_ptr + pid, m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B = x.shape[0]
        per_batch = x.numel() // B
        out = torch.empty(B, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        _batch_mean_kernel[(B,)](
            x, out, B, per_batch,
            BLOCK=BLOCK,
        )
        return out
