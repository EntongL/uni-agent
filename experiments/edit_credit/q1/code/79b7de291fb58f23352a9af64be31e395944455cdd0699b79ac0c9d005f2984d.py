import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, C, M, BLOCK: tl.constexpr):
    # x: (N, C, H, W) -> mean over dim=1 (C), then isneginf
    # out: (N, H, W)
    n = tl.program_id(0)
    hw = tl.program_id(1)
    total = C * M
    acc = tl.zeros((1,), dtype=tl.float32)
    for c in range(0, C):
        base = ((n * C) + c) * M + hw
        acc += tl.load(X + base)
    mean = acc / C
    res = tl.minimum(mean, -float('inf')) == -float('inf')
    tl.store(Out + n * M + hw, res.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        m = h * w
        out = torch.empty((n, h, w), dtype=torch.bool, device=x.device)
        grid = (n, m)
        _mean_isneginf_kernel[grid](x, out, n, c, m, BLOCK=1)
        return out
