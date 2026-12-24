import torch
import torch.nn as nn
import triton
import triton.language as tl


# bucketize with right=False semantics: bucket(x) = number of real boundaries b_j with b_j <= x.
# Out-of-range (padded) boundaries are set to +inf so `b_j <= x` is False and contributes 0.
@triton.jit
def _bucketize_and_kernel(
    x_ptr, y_ptr, out_ptr,
    boundaries_ptr,
    total_elems,
    KB: tl.constexpr,       # real number of boundaries
    KP2: tl.constexpr,      # power-of-two width >= KB for tl.arange
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems

    k_offs = tl.arange(0, KP2)
    kmask = k_offs < KB
    bounds = tl.load(boundaries_ptr + k_offs, mask=kmask, other=float("inf"))  # [KP2] f32

    xv = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))   # [BLOCK]
    yv = tl.load(y_ptr + offs, mask=mask, other=float("-inf"))   # [BLOCK]

    # bucket(x) = sum_j (b_j <= x) over real boundaries. Shape [BLOCK, KP2] -> sum axis=1.
    xb = tl.sum((xv[:, None] >= bounds[None, :]).to(tl.int32), axis=1)  # [BLOCK]
    yb = tl.sum((yv[:, None] >= bounds[None, :]).to(tl.int32), axis=1)  # [BLOCK]

    result = ((xb == yb) & (xb > 0)) & mask
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x, y):
        xr = x.reshape(-1)
        yr = y.reshape(-1)
        total = xr.numel()

        out = torch.empty((total,), device=x.device, dtype=torch.bool)

        bounds = self.boundaries.detach().to(x.device).reshape(-1).contiguous()
        KB = bounds.numel()
        KP2 = triton.next_power_of_2(max(KB, 1))

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _bucketize_and_kernel[grid](
            xr, yr, out,
            bounds,
            total,
            KB=KB,
            KP2=KP2,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(x.shape)
