import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < N
    x = tl.load(X + block, mask=mask)
    nx = tl.where(x == x, -x, x)  # negation: NaN stays NaN, finite -> -x
    isnan = nx != nx               # True iff not a number
    tl.store(Y + block, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
