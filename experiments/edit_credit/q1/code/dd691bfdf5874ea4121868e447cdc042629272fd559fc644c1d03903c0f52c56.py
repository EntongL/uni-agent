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
):
    # Each program handles one row (batch element).
    row = tl.program_id(0)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask = offs_hw < HW
    vals = tl.load(x_ptr + row * (C * HW) + offs_hw[None, :] * C,
                   mask=mask[None, :], other=0.0)
    # vals shape: [C, BLOCK_HW]
    s = tl.sum(vals, axis=1)  # [C]
    total = tl.sum(s, axis=0)
    mean = total / C

    # bucketize: number of boundaries <= mean (torch.bucketize right=False)
    offs_b = tl.arange(0, BLOCK_B)
    bmask = offs_b < N_B
    bounds = tl.load(boundaries_ptr + offs_b, mask=bmask, other=float('inf'))
    idx = tl.sum((bounds <= mean).to(tl.int32), axis=0)
    tl.store(out_ptr + row, idx)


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
        out = torch.empty(N, dtype=torch.int64, device=x.device)
        BLOCK_HW = max(16, triton.next_power_of_2(HW))
        BLOCK_B = max(16, triton.next_power_of_2(N_B))
        _mean_bucketize_kernel[(N,)](
            x, self.boundaries, out,
            C, HW, N_B,
            BLOCK_HW=BLOCK_HW,
            BLOCK_B=BLOCK_B,
            num_warps=4,
        )
        return out
