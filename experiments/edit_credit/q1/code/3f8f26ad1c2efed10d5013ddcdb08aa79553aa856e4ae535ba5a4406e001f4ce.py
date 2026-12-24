import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    boundaries_ptr,
    out_ptr,
    hw,
    BLOCK: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < hw

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(C):
        acc += tl.load(x_ptr + i * hw + row, mask=mask, other=0.0)
    acc = acc / C

    # bucketize: number of boundaries <= acc (matches the reference on this device)
    idx = tl.arange(0, 8)
    bm = idx < NB
    bounds = tl.load(boundaries_ptr + idx, mask=bm, other=1e30)
    count = tl.sum((acc[:, None] >= bounds[None, :]).to(tl.int32), axis=1)
    tl.store(out_ptr + row, count.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        c = shape[1]
        hw = 1
        for s in shape[2:]:
            hw *= s
        out = torch.empty((shape[0], hw), dtype=torch.int64, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(hw, BLOCK),)
        _mean_bucketize_kernel[grid](
            x,
            self.boundaries,
            out,
            hw,
            BLOCK=BLOCK,
            C=c,
            NB=self.boundaries.shape[0],
            num_warps=8,
        )
        return out
