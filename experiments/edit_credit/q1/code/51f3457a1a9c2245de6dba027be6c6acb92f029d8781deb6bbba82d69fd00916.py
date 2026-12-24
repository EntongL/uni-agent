import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float("inf"))
    lt = (vals < threshold) & mask
    all_lt = tl.min(tl.where(lt, 1, 0), 0)
    tl.store(out_ptr + row, all_lt)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _all_lt_kernel[(B,)](x, out, N, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
