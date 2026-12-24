import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, B, C, H, W,
                     BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # Reference: torch.max(x, dim=1, keepdim=True) then torch.log2 on x=[B,C,H,W].
    # torch.max keeps the reduced dim (dim=1 = C) as 1 -> output [B,1,H,W].
    # Reduce over C only, preserving H,W: out[b,0,h,w] = log2(max_c x[b,c,h,w]).
    # One 2D tile [BLOCK_C, BLOCK_W] = contiguous x[b, c0:c0+BC, h0:h0+BC, w0:w0+BC]
    # block (C-major contiguous); max over the C axis (axis 0), then log2.
    b = tl.program_id(0)
    h0 = tl.program_id(1)
    w0 = tl.program_id(2)
    c = tl.arange(0, BLOCK_C)
    w = w0 + tl.arange(0, BLOCK_W)
    base = x_ptr + b * (C * H * W) + h0 * W
    x = tl.load(base + c[:, None] * W + w[None, :])     # [BLOCK_C, BLOCK_W]
    m = tl.max(x, axis=0)                               # [BLOCK_W]
    tl.store(out_ptr + (b * H + h0) * W + w, tl.math.log2(m))


def _max_log2(x, BLOCK_C=128, BLOCK_W=64):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    grid = (B, H, W // BLOCK_W)
    _max_log2_kernel[grid](x, out, B, C, H, W,
                           BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
