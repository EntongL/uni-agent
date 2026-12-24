import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, W, Y,
                      M, C,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    m_idx = offs // C
    c_idx = offs % C

    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + c_idx, mask=mask)

    e = tl.exp(x)
    pos = tl.where(e > 0.0, e, e * w)

    tl.store(Y + offs, pos, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        C = self.in_features
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_prelu_kernel[grid](
            x, self.prelu.weight, y, M, C, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
