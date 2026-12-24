import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, C, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    ptrs = X + (pid * HW + hw) * C + offs
    vals = tl.load(ptrs, mask=mask, other=0.0)
    mean = tl.sum(vals) / C
    is_neg_inf = tl.where(mean < 0, 1.0, 0.0)
    tl.store(Out + pid * HW + hw, is_neg_inf)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        out = torch.empty(n, h, w, dtype=torch.float32, device=x.device)
        grid = (n, hw)
        _mean_isneginf_kernel[grid](x, out, c, hw, BLOCK=32)
        return out
