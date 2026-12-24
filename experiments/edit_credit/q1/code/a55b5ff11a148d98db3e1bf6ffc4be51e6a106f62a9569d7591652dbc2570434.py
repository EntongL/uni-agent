import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_kernel(X, Y, N, C, HW, BLOCK_SIZE: tl.constexpr):
    # X: (N, C, H, W) contiguous, C=1 in this episode but handle generally
    # Step 1: mean over dim=1 (C values) with keepdim -> (N, 1, H, W)
    # Step 2: softmax over dim=1 (which is now size 1) -> all ones
    #
    # For general C: mean over C gives (N, 1, HW), then softmax over dim 1 (size 1) gives all 1s.
    # So output is always all 1s with shape (N, 1, H, W).
    #
    # But to be safe and implement the actual math:
    # For each output position (n, 0, hw):
    #   mean_val = sum over c of X[n, c, hw] / C
    #   softmax over dim 1 of size 1: exp(mean_val - max) / sum(exp(...)) = 1.0
    #
    # So the answer is always 1.0. Let's implement it as a fill with the actual computation.

    n = tl.program_id(0)
    hw_offs = tl.arange(0, BLOCK_SIZE)

    for hw_start in tl.range(0, HW, BLOCK_SIZE):
        hw_idx = hw_start + hw_offs
        mask = hw_idx < HW

        # Compute mean over C for this (n, hw) position
        # X layout: X[n, c, hw] at offset n*C*HW + c*HW + hw
        if C == 1:
            # mean of single value = the value itself
            val = tl.load(X + n * HW + hw_idx, mask=mask, other=0.0)
            mean_val = val
        else:
            # sum over c
            c_vals = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
            for c in tl.range(0, C):
                v = tl.load(X + (n * C + c) * HW + hw_idx, mask=mask, other=0.0)
                c_vals += v
            mean_val = c_vals / C

        # Softmax over dim 1 of size 1: always 1.0
        # exp(mean_val - mean_val) / 1 = 1.0
        result = tl.full((BLOCK_SIZE,), 1.0, dtype=X.dtype.element_ty)

        # Y layout: (N, 1, H, W) -> Y[n, 0, hw] at offset n*HW + hw
        tl.store(Y + n * HW + hw_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _mean_softmax_kernel[(N,)](x, out, N, C, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
