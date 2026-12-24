import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_softmax_kernel(x_ptr, out_ptr, threshold, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    mask_gt = (x > threshold).to(tl.float32)
    # softmax over the row: exp(x - max) / sum
    m = tl.max(mask_gt, axis=0)
    e = tl.exp(mask_gt - m)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    result = e / denom
    tl.store(out_ptr + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold, dim):
        super().__init__()
        self.threshold = threshold
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.shape[self.dim]
        BLOCK_N = triton.next_power_of_2(N)
        _gt_softmax_kernel[(x.shape[0],)](
            x, out, self.threshold, N, BLOCK_N=BLOCK_N
        )
        return out
