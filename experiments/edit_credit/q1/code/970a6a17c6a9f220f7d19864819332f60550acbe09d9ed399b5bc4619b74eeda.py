import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, Y, B, H, W, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for t in range(pid, N, nprog):
        b = t // (H * W)
        rem = t % (H * W)
        h = rem // W
        w = rem % W

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < W
        base = X + (b * H + h) * W
        x = tl.load(base + offs, mask=mask)
        keep = (h >= offs) & mask
        y = tl.where(keep, x, 0.0)
        tl.store(Y + (b * H + h) * W + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        N = B * H * W
        grid = (256,)
        _triu_reshape_kernel[grid](x, out, B, H, W, N, BLOCK_SIZE=triton.next_power_of_2(W))
        return [out[b] for b in range(B)]
