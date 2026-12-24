import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(X, Out, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    base = pid * HW
    vals = tl.load(X + base + offs, mask=mask, other=0.0)
    result = tl.where(vals < 0, 1, 0)
    tl.store(Out + base + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        mean = torch.mean(x, dim=1)
        out = torch.empty(n, h, w, dtype=torch.bool, device=x.device)
        grid = (n,)
        _isneginf_kernel[grid](mean, out, hw, BLOCK=1024)
        return out
