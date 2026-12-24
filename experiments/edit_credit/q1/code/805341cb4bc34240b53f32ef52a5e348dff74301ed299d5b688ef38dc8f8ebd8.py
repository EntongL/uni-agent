import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, C, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    base = (pid * HW + hw) * C
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(0, C):
        total += tl.load(X + base + c)
    mean = tl.sum(total) / C
    tl.store(Out + pid * HW + hw, mean < 0)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        out = torch.empty(n, h, w, dtype=torch.bool, device=x.device)
        grid = (n, hw)
        _mean_isneginf_kernel[grid](x, out, c, hw, BLOCK=32)
        return out
