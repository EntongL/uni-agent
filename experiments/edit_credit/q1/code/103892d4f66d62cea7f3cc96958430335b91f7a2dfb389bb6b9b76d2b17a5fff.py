import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(x_ptr, alpha_ptr, out_ptr, N, in_features,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(x)
    # broadcast: elementwise PReLU with alpha over the last (in_features) dim
    f = offs % in_features
    a = tl.load(alpha_ptr + f, mask=mask)
    out = tl.where(e >= 0, e, a * e)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        in_features = self.prelu.weight.shape[0]
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _prelu_exp_kernel[grid](
            x, self.prelu.weight, out, N, in_features, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
