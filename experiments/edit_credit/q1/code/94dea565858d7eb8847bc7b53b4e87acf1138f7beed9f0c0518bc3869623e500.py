import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, W, BLOCK_W: tl.constexpr):
    # Reference: torch.max(x, dim=1, keepdim=True) then torch.log2 on x=[B,C,H,W].
    # The reduction is over the last dim (W, dim=3): per contiguous row x[b,c,h,:],
    # take max over W then log2 -> out[b,c,h,0].
    # 3D grid (B, C, H//BLOCK_H): per program handle BLOCK_H contiguous rows, each
    # reduced over its W (contiguous stride 1).
    b = tl.program_id(0)
    c = tl.program_id(1)
    ht = tl.program_id(2)
    h = ht * BLOCK_H + tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    x_base = x_ptr + ((b * C + c) * H + h)[:, None] * W + w[None, :]
    m = tl.max(tl.load(x_base), axis=1)
    out_base = out_ptr + ((b * C + c) * H + h)
    tl.store(out_base, tl.math.log2(m))


def _max_log2(x, BLOCK_H=1, BLOCK_W=1024):
    B, C, H, W = x.shape
    out = torch.empty((B, C, H, 1), dtype=x.dtype, device=x.device)
    grid = (B, C, H // BLOCK_H)
    _max_log2_kernel[grid](x, out, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
