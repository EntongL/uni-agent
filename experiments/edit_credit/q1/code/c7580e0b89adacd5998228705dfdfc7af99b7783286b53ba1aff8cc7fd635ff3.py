import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(
    x_ptr, out_ptr,
    B, D, H, W, threshold,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # x shape: [B, D, H, W]
    # out shape: [H, W]
    # For each (h, w): find first d in [0,D) where all b in [0,B): x[b,d,h,w] > threshold
    #
    # Each program handles a BLOCK_H x BLOCK_W tile of the output.
    pid = tl.program_id(0)
    num_w_tiles = W // BLOCK_W
    h_start = (pid // num_w_tiles) * BLOCK_H
    w_start = (pid % num_w_tiles) * BLOCK_W

    h_off = h_start + tl.arange(0, BLOCK_H)
    w_off = w_start + tl.arange(0, BLOCK_W)

    result = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int64)
    found = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)

    for d in range(0, D):
        # Load x[b, d, h, w] for all b, this d, and the h/w tile
        # x[b, d, h, w] offset: b * D * H * W + d * H * W + h * W + w
        # We need all b: x[b, d, h, w] > threshold
        # Load [B, BLOCK_H, BLOCK_W] - but B=3, so loop over b
        all_b = tl.ones((BLOCK_H, BLOCK_W), dtype=tl.int32)
        for b in range(0, B):
            offsets = b * D * H * W + d * H * W + h_off[:, None] * W + w_off[None, :]
            tile = tl.load(x_ptr + offsets)
            all_b = all_b & (tile > threshold).to(tl.int32)
        # If all_b is 1 and not yet found, record d
        result = tl.where((all_b == 1) & (found == 0), d, result)
        found = found | (all_b & (1 - found))

    tl.store(out_ptr + h_off[:, None] * W + w_off[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        B, D, H, W = x.shape
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        BLOCK_H = 16
        BLOCK_W = 16
        num_h_tiles = H // BLOCK_H
        num_w_tiles = W // BLOCK_W
        grid = (num_h_tiles * num_w_tiles,)
        _argmax_kernel[grid](
            x, out, B, D, H, W, self.threshold_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_D=D,
            num_warps=4,
        )
        return out
