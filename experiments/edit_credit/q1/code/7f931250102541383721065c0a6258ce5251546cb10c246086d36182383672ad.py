import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, A, Y, IC, N, BLOCK_SIZE: tl.constexpr):
    # X is [N, IC] contiguous; channel c = row % IC carries alpha[c].
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = row * IC
    x = tl.load(X + base + offs)
    ex = tl.exp(x)
    c = (row % IC)
    alpha = tl.load(A + c)
    out = tl.where(ex > 0.0, ex, ex * alpha)
    tl.store(Y + base + offs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        # learnable alpha buffer of size in_features (nn.PReLU default init)
        self.alpha = nn.Parameter(torch.empty(in_features))
        nn.init.constant_(self.alpha, 0.25)

    def forward(self, x):
        IC = self.in_features
        # nn.PReLU default: dim=1, in_features == x.shape[1]
        S = x.shape
        if len(S) == 2:
            pre, post = S[0], ()
        else:
            pre = S[0]
            post = S[2:]
        # move channel axis (1) to last: [pre, IC, *post] -> [pre*post, IC]
        xr = x.reshape(pre, IC, -1).permute(0, 2, 1).reshape(-1, IC).contiguous()
        N = xr.shape[0]
        alpha = self.alpha.to(x.dtype)
        y = torch.empty_like(xr)
        BLOCK_SIZE = max(triton.next_power_of_2(IC), 16)
        _exp_prelu_kernel[(N,)](xr, alpha, y, IC, N, BLOCK_SIZE=BLOCK_SIZE)
        # undo: [N, IC] -> [pre, post, IC] -> [pre, IC, *post]
        y = y.reshape(pre, -1, IC).permute(0, 2, 1).reshape(pre, IC, *post)
        return y
