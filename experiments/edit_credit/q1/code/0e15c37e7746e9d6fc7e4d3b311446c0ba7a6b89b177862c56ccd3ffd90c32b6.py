import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, A, Y, IC, R, C, BLOCK_SIZE: tl.constexpr):
    # X/Y are 4D [B, IC, R, C] contiguous; channel axis is dim 1.
    # Each program handles a 1D tile of consecutive output elements.
    offs = tl.arange(0, BLOCK_SIZE)
    # flat index -> (b, c, r, cc); elementwise so we can compute per element
    # flatten last two dims: total trailing = R*C
    T = R * C
    b = tl.program_id(0)
    base = b * IC * T
    # loop over the IC*T elements for this batch row in tiles
    for start in tl.range(0, IC * T, BLOCK_SIZE):
        idx = start + offs
        c = (idx // T) % IC
        alpha = tl.load(A + c)
        x = tl.load(X + base + idx)
        ex = tl.exp(x)
        out = tl.where(ex > 0.0, ex, ex * alpha)
        tl.store(Y + base + idx, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        # learnable alpha buffer of size in_features (nn.PReLU default init)
        self.alpha = nn.Parameter(torch.empty(in_features))
        nn.init.constant_(self.alpha, 0.25)

    def forward(self, x):
        S = x.shape
        IC = self.in_features
        if len(S) == 4:
            B, Ic, R, C = S
        else:
            # fallback 2D: [B, IC]
            B, Ic = S
            R, C = 1, 1
        y = torch.empty_like(x)
        alpha = self.alpha.to(x.dtype)
        BLOCK_SIZE = 256
        _exp_prelu_kernel[(B,)](x, alpha, y, IC, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
