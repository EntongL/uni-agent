import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, H, W, Threshold, BLOCK_HW: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    # X is [N, H, W]; for each (h, w) column over N, compute all(x > threshold)
    # then argmax over N of the resulting bool (first True index, else 0).
    n = tl.program_id(2)  # not used; grid over N handled via loop
    # We process the full N dimension in one program.
    N = tl.num_programs(2)
    # Load the column of N values at (h, w)
    # X layout: [N, H, W] contiguous -> stride H*W for N, W for H, 1 for W
    offs = tl.arange(0, N)
    col = tl.load(X + offs * H * W + h * W + w)
    mask_all = col > Threshold
    # all over N: product of the bools
    all_val = tl.min(mask_all.to(tl.int32))
    # argmax over N of mask_all (first index where True). If none True -> 0.
    # We want, for this (h,w), the index n* in [0,N) of the first True in the
    # N-vector mask_all. But argmax_dim=0 means reduce over N producing a
    # [H, W] output where out[h, w] = argmax_n(mask_all[n]).
    # Find first True index:
    # Use a trick: index of max where we prefer smaller index on ties.
    # score = mask_all ? (N - n) : -1 ; argmax of score gives smallest n with True.
    idx = tl.arange(0, N)
    score = tl.where(mask_all, N - idx, -1)
    best = tl.max(score)
    if best >= 0:
        result = N - best
    else:
        result = 0
    tl.store(Out + h * W + w, result.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        N, H, W = x.shape
        out = torch.empty((H, W), dtype=torch.int64, device=x.device)
        grid = (H, W, 1)
        _all_argmax_kernel[grid](
            x, out, H, W, self.threshold_value,
            BLOCK_HW=1,
            num_warps=1,
        )
        return out
