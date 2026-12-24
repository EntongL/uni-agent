import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=0.0)
    is_neg = (vals == float('-inf'))
    result = tl.where(is_neg, 0.0, float('-inf'))
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = (1,)
        _isneginf_log_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
