import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_select_kernel(x_ptr, out_ptr, B, H, W, BLOCK_SIZE: tl.constexpr):
    # Enumerate the B*H*W row-major (b, r, c) positions of x and gather the
    # lower-triangular ones (c <= r, c < W) into out in masked_select order.
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = i < B * H * W

    c = i % W
    t = i // W
    r = t % H
    b = t // H

    keep = valid & (c <= r) & (c < W)
    idx = (b * H + r) * W + c
    x = tl.load(x_ptr + idx, mask=keep, other=0.0)

    # masked_select output index: for row r there are (W+1) lower-triangular
    # slots, kept cols are c < W.  out_i = (b*H + r)*(W+1) + c.
    out_i = (b * H + r) * (W + 1) + c

    tl.store(out_ptr + out_i, x, mask=keep)


def _tril_total(B, H, W):
    per = (W * (W + 1) // 2) if H <= W else ((H - W) * W + W * (W + 1) // 2)
    return B * per


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, mask_value: float):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        total = _tril_total(B, H, W)
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        if total == 0:
            return out
        N = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tril_select_kernel[grid](x, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
