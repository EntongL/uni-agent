import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(X, OUT,
                         B, C, H, W,
                         THRESHOLD,
                         BLOCK_C: tl.constexpr,
                         BLOCK_HW: tl.constexpr):
    # Fixed grid of 256 programs; each loops over all (b,h,w) positions with a
    # stride of num_programs(0).  For each position it reduces over the C
    # channels (dim=1) with a 2D tile, matching torch.argmax(x, dim=1).
    #
    # torch.argmax returns the FIRST (smallest) index on ties.  We replicate
    # that exactly:
    #   * clamp to [0, T] in the input's native dtype (matches nn.ReLU6)
    #   * x_best = max over channels (native dtype, exact vs torch)
    #   * best_idx = min channel index c where x[c] == x_best
    # Comparing in the native dtype reproduces torch's tie-breaking bit-for-bit.
    HW = H * W
    N = B * HW
    c_offs = tl.arange(0, BLOCK_C)
    hw_offs = tl.arange(0, BLOCK_HW)
    c_mask = c_offs < C
    hw_mask = hw_offs < HW
    c2d = c_offs[:, None]
    hw2d = hw_offs[None, :]
    cm2d = c_mask[:, None]
    hw2d_mask = hw_mask[None, :]

    for pos in range(tl.program_id(0), N, tl.num_programs(0)):
        b = pos // HW
        hw = pos % HW
        base = X + b * C * HW
        # tile[c, hw] = x[b, c, hw]
        ptrs = base + c2d * HW + hw2d
        x = tl.load(ptrs, mask=cm2d & hw2d_mask, other=float("-inf"))
        # nn.ReLU6: clamp to [0, T] in the native dtype.
        x = tl.maximum(x, 0.0)
        x = tl.minimum(x, THRESHOLD)
        # max value over channels for each spatial position (row-wise max).
        x_best = tl.max(x, axis=0)  # shape [BLOCK_HW]
        # channels that attain the max; pick the smallest channel index.
        is_max = (x == x_best[None, :]) & cm2d & hw2d_mask
        # large sentinel for non-max channels so min picks the smallest max-c.
        c_sentinel = tl.where(is_max, c2d, C)
        best_idx = tl.min(c_sentinel, axis=0)  # shape [BLOCK_HW]
        # store pointer/value/mask are all 1D over the spatial positions.
        tl.store(OUT + b * HW + hw_offs, best_idx.to(tl.int64), mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        # Reference Model is constructed with (num_channels, relu6_threshold).
        # The evaluator passes get_init_inputs() = [num_channels, relu6_threshold].
        # nn.ReLU6() defaults to threshold 6.0; match the reference exactly.
        if len(args) >= 2:
            self.relu6_threshold = float(args[1])
        elif "relu6_threshold" in kwargs:
            self.relu6_threshold = float(kwargs["relu6_threshold"])
        else:
            self.relu6_threshold = 6.0

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), dtype=torch.int64, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = triton.next_power_of_2(HW)
        _relu6_argmax_kernel[(256,)](
            x, out, B, C, H, W, self.relu6_threshold,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
