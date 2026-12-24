import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, C, H, W, BLOCK: tl.constexpr):
    # X shape: (N, C, H, W). Reduce over dim 1 (C).
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)
    base = (n * C) * H * W
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(C):
        offs = tl.arange(0, BLOCK)
        x = tl.load(X + base + c * H * W + h * W + offs, mask=offs < W, other=0.0)
        acc += x
    result = acc / C
    out_mask = tl.arange(0, BLOCK) < W
    tl.store(Out + n * H * W + h * W + tl.arange(0, BLOCK),
             result < float('-inf'), mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((n, h, w), dtype=torch.bool, device=x.device)
        grid = (n, h, w)
        _mean_isneginf_kernel[grid](x, out, c, h, w, BLOCK=w)
        return out
