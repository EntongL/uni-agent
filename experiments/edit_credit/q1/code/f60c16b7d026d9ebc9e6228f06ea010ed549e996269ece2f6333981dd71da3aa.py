import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr, boundaries_ptr, out_ptr,
    C, HW, N_B,
    BLOCK_HW: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one batch element; loops over HW tiles.
    # x is [N, C, HW]; mean over channel dim (dim=1).
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    offs_b = tl.arange(0, BLOCK_B)
    bmask = offs_b < N_B
    bounds = tl.load(boundaries_ptr + offs_b, mask=bmask, other=float('inf'))

    base = x_ptr + row * (C * HW)
    for hw0 in range(0, HW, BLOCK_HW):
        offs_hw = hw0 + tl.arange(0, BLOCK_HW)
        mask = offs_hw < HW
        # offs_hw[:, None] is the spatial index, offs_c[None, :] is the channel.
        vals = tl.load(base + offs_c[None, :] * HW + offs_hw[:, None],
                       mask=mask[:, None] & cmask[None, :], other=0.0)
        # vals shape: [BLOCK_HW, BLOCK_C]; mean over channel dim (dim=1)
        means = tl.sum(vals, axis=1) / C
        idx = tl.sum((means[:, None] >= bounds[None, :]).to(tl.int32), axis=1)
        tl.store(out_ptr + row * HW + offs_hw, idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        HW = H * W
        N = x.shape[0]
        N_B = self.boundaries.shape[0]
        out = torch.empty(N, HW, dtype=torch.int64, device=x.device)
        BLOCK_HW = 128
        BLOCK_B = max(16, triton.next_power_of_2(N_B))
        BLOCK_C = max(16, triton.next_power_of_2(C))
        _mean_bucketize_kernel[(N,)](
            x, self.boundaries, out,
            C, HW, N_B,
            BLOCK_HW=BLOCK_HW,
            BLOCK_B=BLOCK_B,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
