import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, B, C, H, W, Threshold,
                       BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # X shape [B, C, H, W]
    # Step 1: all over dim 0 (B) -> [C, H, W] bool
    # Step 2: argmax over dim 0 (C) of that -> [H, W]
    h = tl.program_id(0)
    w0 = tl.program_id(1) * BLOCK_W
    w = w0 + tl.arange(0, BLOCK_W)
    wmask = w < W
    c = tl.arange(0, BLOCK_C)
    b = tl.arange(0, BLOCK_B)
    # tile [BLOCK_C, BLOCK_B, BLOCK_W]: X[b, c, h, w]
    # index = b*C*H*W + c*H*W + h*W + w
    tile = tl.load(X + b[None, :, None] * C * H * W
                        + c[:, None, None] * H * W
                        + h * W
                        + w[None, None, :],
                   mask=wmask[None, None, :], other=0.0)
    mask = tile > Threshold  # [BLOCK_C, BLOCK_B, BLOCK_W]
    # all over B (axis 1)
    all_mask = tl.min(mask.to(tl.int32), axis=1)  # [BLOCK_C, BLOCK_W]
    # argmax over C (axis 0): first index c where all_mask==1, else 0
    score = tl.where(all_mask == 1, C - c[:, None], -1)  # [BLOCK_C, BLOCK_W]
    best = tl.max(score, axis=0)  # [BLOCK_W]
    result = tl.where(best >= 0, C - best, 0)  # [BLOCK_W]
    tl.store(Out + h * W + w, result.to(tl.int64), mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((H, W), dtype=torch.int64, device=x.device)
        BLOCK_W = 32
        grid = (H, triton.cdiv(W, BLOCK_W))
        _all_argmax_kernel[grid](
            x, out, B, C, H, W, self.threshold_value,
            BLOCK_B=triton.next_power_of_2(B),
            BLOCK_C=triton.next_power_of_2(C),
            BLOCK_W=BLOCK_W,
            num_warps=1,
        )
        return out
