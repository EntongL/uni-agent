import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    neg = -x
    isnan = tl.isnan(neg)
    tl.store(OUT + offs, isnan)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty(x_in.shape, dtype=torch.bool, device=x_in.device)
        BLOCK_SIZE = 256
        n = x_in.numel()
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](x_in, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
