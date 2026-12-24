import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    num_elements,
    NUM_B: tl.constexpr,
):
    # One program per batch row.
    row = tl.program_id(0)
    base = row * num_elements
    offs = tl.arange(0, 64)
    mask = offs < num_elements
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / num_elements
    count = tl.zeros([1], dtype=tl.int32)
    for b in tl.static_range(NUM_B):
        bnd = tl.load(boundaries_ptr + b)
        count += (mean > bnd).to(tl.int32)
    tl.store(out_ptr + row, count)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        num_elements = int(torch.prod(torch.tensor(shape[1:])))
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        num_b = self.boundaries.numel()
        _mean_bucketize_kernel[(x.shape[0],)](
            x,
            out,
            self.boundaries,
            num_elements,
            NUM_B=num_b,
        )
        return out
