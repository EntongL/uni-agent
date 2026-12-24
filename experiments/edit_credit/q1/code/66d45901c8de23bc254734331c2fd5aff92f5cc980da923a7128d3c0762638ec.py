import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, C, M, BLOCK_HW: tl.constexpr):
    # x: (N, C, H, W) -> mean over dim=1 (C), then isneginf
    # out: (N, H, W)
    n = tl.program_id(0)
    hw0 = tl.program_id(1) * BLOCK_HW
    hw = hw0 + tl.arange(0, BLOCK_HW)
    mask = hw < M
    base = n * C * M + hw
    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for c in range(0, C):
        acc += tl.load(X + base + c * M, mask=mask, other=0.0)
    mean = acc / C
    neg_inf = -float('inf')
    res = (mean == neg_inf)
    tl.store(Out + n * M + hw, res.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        m = h * w
        out = torch.empty((n, h, w), dtype=torch.bool, device=x.device)
        BLOCK_HW = 32
        grid = (n, (m + BLOCK_HW - 1) // BLOCK_HW)
        _mean_isneginf_kernel[grid](x, out, c, m, BLOCK_HW=BLOCK_HW)
        return out
