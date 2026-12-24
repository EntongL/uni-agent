import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, C, H, W, BLOCK: tl.constexpr):
    n = tl.num_programs(0)
    total = C * H * W
    for base in range(0, total, BLOCK * n):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        # x input layout: (batch, C, H, W); batch fixed at 0 for elementwise
        x_val = tl.load(X + c * H * W + h * W + w, mask=mask, other=0)
        # roll by 1 along dim=1 (the permuted channels dim, original channel)
        c_prev = (c - 1) % C
        x_prev = tl.load(X + c_prev * H * W + h * W + w, mask=mask, other=0)
        out = tl.bitwise_xor(x_val, x_prev)
        tl.store(Out + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (256,)
        _permute_xor_kernel[grid](x, out, C, H, W, BLOCK=1024)
        return out
