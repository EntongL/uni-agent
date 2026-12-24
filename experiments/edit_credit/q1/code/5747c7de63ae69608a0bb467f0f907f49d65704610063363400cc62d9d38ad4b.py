import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    NUM_BOUNDARIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x shape: (N, C, HW). out shape: (N, HW)
    # Each program handles one (n, hw_block) tile.
    n = tl.program_id(0)
    hwp = tl.program_id(1)

    hw_offs = hwp * BLOCK + tl.arange(0, BLOCK)
    hw_mask = hw_offs < HW

    # sum over channels for each hw position
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in tl.static_range(C):
        vals = tl.load(
            x_ptr + (n * C + c) * HW + hw_offs, mask=hw_mask, other=0.0
        ).to(tl.float32)
        acc += vals
    mean = acc / C

    # bucketize (right=False): count boundaries b such that b <= mean
    bidx = tl.arange(0, NUM_BOUNDARIES)
    bvals = tl.load(boundaries_ptr + bidx)
    cnt = tl.sum((bvals[None, :] <= mean[:, None]).to(tl.int32), axis=1)
    tl.store(out_ptr + n * HW + hw_offs, cnt, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )
        self._num_boundaries = len(boundaries)

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape[0], x.shape[1]
        HW = x.shape[2] * x.shape[3]
        out = torch.empty(N, HW, dtype=torch.int64, device=x.device)
        BLOCK = 128
        grid = (N, (HW + BLOCK - 1) // BLOCK)
        _mean_bucketize_kernel[grid](
            x,
            out,
            self.boundaries,
            C=C,
            HW=HW,
            NUM_BOUNDARIES=self._num_boundaries,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
