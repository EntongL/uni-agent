import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    H: tl.constexpr, W: tl.constexpr,
    D: tl.constexpr,
    threshold: tl.constexpr,
    argmax_dim: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # x shape: (batch, D, H, W)
    # result shape: (batch, D) when argmax_dim == 0
    # For each (b, d): all(x[b,d,h,w] > threshold) over (h,w); then argmax over d.
    b = tl.program_id(0)
    d = tl.program_id(1)

    # load the full (H, W) plane for this (b, d)
    offs_h = tl.arange(0, BLOCK_HW)
    offs_w = tl.arange(0, BLOCK_HW)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
    plane = tl.load(x_ptr + ((b * D + d) * H) * W + offs_h[:, None] * W + offs_w[None, :],
                    mask=mask, other=float('-inf'))
    all_ok = tl.min(tl.where(plane > threshold, 1.0, 0.0), axis=0)  # scalar 1.0 if all
    val = tl.max(all_ok)  # scalar
    tl.store(out_ptr + b * D + d, val)


@triton.jit
def _argmax_over_d_kernel(
    x_ptr, out_ptr,
    D: tl.constexpr,
):
    # x shape: (batch, D)  (float, 1.0 where all passed)
    # out shape: (batch,)
    b = tl.program_id(0)
    offs_d = tl.arange(0, D)
    vals = tl.load(x_ptr + b * D + offs_d)
    # argmax: index of max; torch.argmax returns first max
    max_val = tl.max(vals)
    # first index where vals == max_val
    is_max = (vals == max_val)
    idx = tl.min(tl.where(is_max, offs_d, D))
    tl.store(out_ptr + b, idx)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, D, H, W = x.shape
        dev = x.device
        # intermediate: (batch, D)
        inter = torch.empty((batch, D), dtype=torch.float32, device=dev)
        out = torch.empty((batch,), dtype=torch.int64, device=dev)

        BLOCK_HW = 1
        while BLOCK_HW < H:
            BLOCK_HW *= 2
        while BLOCK_HW < W:
            BLOCK_HW *= 2

        _all_argmax_kernel[(batch, D)](
            x, inter,
            H=H, W=W, D=D,
            threshold=self.threshold_value,
            argmax_dim=self.argmax_dim,
            BLOCK_HW=BLOCK_HW,
        )
        _argmax_over_d_kernel[(batch,)](
            inter, out,
            D=D,
        )
        return out
