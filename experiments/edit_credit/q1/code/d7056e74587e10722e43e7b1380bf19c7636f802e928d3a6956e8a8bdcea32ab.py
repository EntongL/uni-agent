import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, R: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, R)
    base = row * R
    a = tl.load(alpha)

    # P(x) = max(x,0) + a * min(x,0)   (a = nn.PReLU scalar weight, fp32)
    x = tl.load(X + base + offs)
    p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)

    # L2 norm over dim=1 (flattened C*H*W), fp32 to match F.normalize.
    # Scalar ss is produced once and never carried/accumulated across a loop.
    ss = tl.sum(p * p)
    norm = tl.sqrt(ss)

    tl.store(Y + base + offs, p / norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        r = C * H * W
        out = torch.empty_like(x)
        # R=C*H*W=512. num_warps=1 keeps the one-shot 512-element reduction on a
        # single warp so its UB footprint stays under BiShengIR's 1572864-bit limit.
        # (maxnreg is not a recognized kwarg on this Ascend Triton backend; dropped.)
        _prelu_normalize_kernel[(N,)](
            x, out, alpha, R=r, num_warps=1
        )
        return out
