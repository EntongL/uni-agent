import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scatter_kernel(x_ptr, out_ptr, B, H, W, BLOCK_SIZE: tl.constexpr):
    k = tl.program_id(0)
    # row-major enumeration of lower-triangular (r,c) with c<=r over (H,W)
    r = k // (H + 1)
    c = k % (H + 1)
    b = r // H
    rr = r % H
    # masked_select keeps only c < W; row-major within each batch
    if c < W:
        x = tl.load(x_ptr + ((b * H + rr) * W + c))
        tl.store(out_ptr + k, x)


def _tril_count(H: int, W: int) -> int:
    # sum_{r=0}^{H-1} min(r+1, W)  (lower triangular over (H, W), row-major)
    if H <= W:
        return H * (H + 1) // 2
    # H > W: full rows for r >= W-1, partial for r in [0, W-1]
    full = H - W          # rows r = W..H-1 keep W elements each
    partial = W * (W + 1) // 2  # rows r = 0..W-1 keep r+1 each
    return full * W + partial


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, mask_value: float):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        total = B * _tril_count(H, W)
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        if total == 0:
            return out
        _scatter_kernel[(total,)](x, out, B, H, W, BLOCK_SIZE=1)
        return out
