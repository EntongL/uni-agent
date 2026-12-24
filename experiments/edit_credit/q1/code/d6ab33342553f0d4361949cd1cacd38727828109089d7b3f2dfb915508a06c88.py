import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, B, C, H, W, BLOCK_W: tl.constexpr):
    n = tl.num_programs(0)
    total = B * H * W * C
    for base in range(0, total, BLOCK_W * n):
        idx = base + tl.program_id(0) * BLOCK_W + tl.arange(0, BLOCK_W)
        mask = idx < total
        # permuted output layout: (B, H, W, C)
        c = idx % C
        hw = idx // C
        w = hw % W
        h = hw // W
        b = h // H
        w_prev = (w - 1) % W
        # original layout: (B, C, H, W)
        off = (b * C + c) * H * W + h * W + w
        off_prev = (b * C + c) * H * W + h * W + w_prev
        cur = tl.load(X + off, mask=mask, other=0)
        prev = tl.load(X + off_prev, mask=mask, other=0)
        out = cur ^ prev
        tl.store(Out + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](x, out, B, C, H, W, BLOCK_W=1024)
        return out
