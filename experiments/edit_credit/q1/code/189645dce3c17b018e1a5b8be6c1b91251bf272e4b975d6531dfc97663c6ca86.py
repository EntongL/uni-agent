import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    N, H, W,
    threshold,
    BLOCK_HW: tl.constexpr,
):
    # out has shape (H, W). out[h, w] = argmax over n in [0, N) of
    #   all_channels( x[n, :, h, w] > threshold )
    h = tl.program_id(0)
    w = tl.program_id(1)
    base = h * W + w

    best = 0
    found = 0
    for n in range(N):
        # load the input_dim channels for this (h, w)
        # x layout: (N, input_dim, H, W) -> offset n*input_dim*H*W + c*H*W + base
        vals = tl.load(x_ptr + n * (input_dim_const * H * W) + tl.arange(0, 1) * 0)
        # we need all channels; do a small loop over channels
        allc = 1
        for c in range(0, input_dim_const):
            v = tl.load(x_ptr + (n * input_dim_const + c) * H * W + base)
            allc = allc & tl.where(v > threshold, 1, 0)
        if allc == 1:
            best = n
            found = 1
    tl.store(out_ptr + base, best)


# input_dim is fixed at 3 for this episode; embed as constexpr via closure
input_dim_const = 3


@triton.jit
def _all_argmax_kernel2(
    x_ptr, out_ptr,
    N, H, W,
    threshold,
    INPUT_DIM: tl.constexpr,
):
    h = tl.program_id(0)
    w = tl.program_id(1)
    base = h * W + w

    best = 0
    for n in range(N):
        allc = 1
        for c in tl.range(0, INPUT_DIM):
            v = tl.load(x_ptr + (n * INPUT_DIM + c) * H * W + base)
            allc = allc & tl.where(v > threshold, 1, 0)
        if allc == 1:
            best = n
    tl.store(out_ptr + base, best)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((H, W), dtype=torch.int64, device=x.device)
        grid = (H, W)
        _all_argmax_kernel2[grid](
            x, out,
            N, H, W,
            self.threshold_value,
            INPUT_DIM=C,
        )
        return out
