import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, B, C, H, W, BLOCK: tl.constexpr):
    n = tl.num_programs(0)
    total = B * H * W * C
    for base in range(0, total, BLOCK * n):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # permuted layout: (B, H, W, C)
        c = idx % C
        rem = idx // C
        w = rem % W
        hw = rem // W
        h = hw % H
        b = hw // H
        h_prev = (h - 1) % H
        # original layout: (B, C, H, W)
        off = (b * C + c) * H * W + h * W + w
        off_prev = (b * C + c) * H * W + h_prev * W + w
        x_val = tl.load(X + off, mask=mask, other=0)
        x_prev = tl.load(X + off_prev, mask=mask, other=0)
        out = x_val ^ x_prev
        tl.store(Out + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        permuted = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](x, permuted, B, C, H, W, BLOCK=1024)
        return torch.permute(permuted, (0, 3, 1, 2))
