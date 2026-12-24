import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    n,
    BLOCK: tl.constexpr,
    NUM_B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    count = tl.zeros([BLOCK], dtype=tl.int32)
    for b in tl.static_range(NUM_B):
        bnd = tl.load(boundaries_ptr + b)
        count += (x > bnd).to(tl.int32)
    tl.store(out_ptr + offs, count, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(n, dtype=torch.int64, device=x.device)
        num_b = self.boundaries.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _mean_bucketize_kernel[grid](
            x,
            out,
            self.boundaries,
            n,
            BLOCK=BLOCK,
            NUM_B=num_b,
        )
        return out
