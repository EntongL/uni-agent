import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Reference: F.gelu(torch.sign(x)).  sign(x) in {-1, 0, 1}, and
    # gelu(z) = 0.5 * z * (1 + erf(z / sqrt(2))).  With z in {-1,0,1}:
    #   z=+1 -> 1.0
    #   z= 0 -> 0.0
    #   z=-1 -> -0.5 * (1 - erf(1/sqrt(2)))
    # The sign is computed from pure comparison + arithmetic (NOT tl.where,
    # which is unreliable on this NPU backend).  The final mapping to the
    # three constants also uses only comparisons + arithmetic.
    s = (x > 0).to(tl.float32) - (x < 0).to(tl.float32)   # -1, 0, or +1
    neg = (s < 0).to(tl.float32)                           # 1 only when s == -1
    y = s - neg * 0.5 * (1.0 - 0.6826894921370859)         # +1 / 0 / -0.158808...
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
