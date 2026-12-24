import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, OUT, B, H, W, THRESH, C):
    pid = tl.program_id(0)
    # pid indexes (h, w): h = pid // W, w = pid % W
    h = pid // W
    w = pid % W
    # X shape: [B, C, H, W]
    # Step 1: for each channel c in [0, C), check if ALL B elements > THRESH
    #   x[b, c, h, w] for b in [0, B)
    # Step 2: argmax over C channels of the resulting boolean vector
    c = tl.arange(0, C)
    # Load all B elements for each channel: shape [C, B]
    # index: b * C * H * W + c * H * W + h * W + w
    b = tl.arange(0, B)
    # We need a 2D load: [C, B]
    # index = b[None, :] * C * H * W + c[:, None] * H * W + h * W + w
    vals = tl.load(X + b[None, :] * C * H * W + c[:, None] * H * W + h * W + w)
    # all over B (axis 1): shape [C]
    all_gt = tl.min(tl.where(vals > THRESH, 1, 0), axis=1)
    # argmax over C: first index where all_gt == 1
    # If all are 0, argmax returns 0
    # If any are 1, argmax returns the first index with 1
    # argmax of boolean: find first 1
    idx = tl.argmax(all_gt, axis=0)
    tl.store(OUT + h * W + w, idx)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        grid = (H * W,)
        _all_argmax_kernel[grid](x, out, B, H, W, self.threshold_value, C)
        return out
