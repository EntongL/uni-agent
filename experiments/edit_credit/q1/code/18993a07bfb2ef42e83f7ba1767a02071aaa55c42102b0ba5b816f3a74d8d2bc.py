import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, B, C, H, W,
                     CWH, HW,
                     BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # Reference: torch.max(x, dim=1, keepdim=True) then torch.log2 on x=[B,C,H,W].
    # torch.max keeps the reduced dim (dim=1 = C) as 1 -> output [B,1,H,W].
    # Reduce over C only, preserving H,W: out[b,0,h,w] = log2(max_c x[b,c,h,w]).
    #
    # Grid (B, H) -> total B*H = 32768 programs, each <= 65535. Each program owns
    # one (b, h) slice (contiguous C*W floats) and loops over W in 2D tiles
    # [BLOCK_C, BLOCK_W]; within a tile the C axis is contiguous (stride 1), so
    # tl.max(tile, axis=0) reduces over C.
    b = tl.program_id(0)
    h = tl.program_id(1)
    base = x_ptr + b * CWH + h * W          # x[b, 0, h, 0]
    c = tl.arange(0, BLOCK_C)               # constexpr -> valid arange
    rowbase = base + c[:, None] * W         # [BLOCK_C, 1]
    outrow = out_ptr + b * HW + h * W
    for off in tl.range(0, W, BLOCK_W):
        w = off + tl.arange(0, BLOCK_W)     # constexpr -> valid arange
        x = tl.load(rowbase + w[None, :])   # [BLOCK_C, BLOCK_W] contiguous
        m = tl.max(x, axis=0)               # reduce over C -> [BLOCK_W]
        tl.store(outrow + w, tl.math.log2(m))


def _max_log2(x, BLOCK_C=128, BLOCK_W=64):
    B, C, H, W = x.shape
    HW = H * W
    CWH = C * HW
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    grid = (B, H)                            # 64*512 = 32768 <= 65535
    _max_log2_kernel[grid](x, out, B, C, H, W, CWH, HW,
                           BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
