import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, H, W, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK)
    offs_w = tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for h in range(H):
        for w in range(W):
            ptr = X + n * H * W + h * W + w
            total += tl.load(ptr)
    mean = tl.sum(total) / (H * W)
    tl.store(Out + n, mean < 0)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty(n, dtype=torch.bool, device=x.device)
        grid = (n,)
        _mean_isneginf_kernel[grid](x, out, n, h, w, BLOCK=32)
        return out
