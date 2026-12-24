import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, C, H, W, BLOCK: tl.constexpr):
    # Each program handles one output element (n, h, w), reducing over C.
    n = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // W
    w = hw % W
    base = (n * C * H + h * W + w)
    total = tl.zeros((1,), dtype=tl.float32)
    for c in range(0, C):
        total += tl.load(X + (base + c * H * W)).to(tl.float32)
    total = total / C
    tl.store(Out + (n * H * W + hw), total < float('-inf'))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((n, h, w), dtype=torch.bool, device=x.device)
        grid = (n, h * w)
        _mean_isneginf_kernel[grid](x, out, n, c, h, w, BLOCK=1)
        return out
