import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     C, H, W,
                     CWH,
                     BLOCK_CW: tl.constexpr,
                     W_TILE: tl.constexpr):
    pid0 = tl.program_id(0)  # b
    pid1 = tl.program_id(1)  # h
    pid2 = tl.program_id(2)  # w-block

    # x[b, c, h, w] contiguous: offset = b*CWH + h*CW + c*W + w
    # Each program handles one (b, h, w-block): a [C, W_TILE] = 128*256 = 32768 flat tile,
    # contiguous in memory. Reduce max over the C dim (axis 0), then log2, then store.
    # No reduction loop => only one in-flight load tile lives in UB (no multi-buffer growth).
    base = x_ptr + pid0 * CWH + pid1 * C
    cw = tl.arange(0, BLOCK_CW)
    w = pid2 * W_TILE + (cw % W_TILE)

    offs = base + cw // W_TILE * W + w
    v = tl.load(offs)                       # flat [C*W_TILE]
    v = tl.reshape(v, (BLOCK_CW // W_TILE, W_TILE))  # [C, W_TILE]
    res = tl.math.log2(tl.max(v, 0))        # [W_TILE]

    offs_out = out_ptr + pid0 * (H * W) + pid1 * W + pid2 * W_TILE + tl.arange(0, W_TILE)
    tl.store(offs_out, res)


def _max_log2(x):
    B, C, H, W = x.shape
    W_TILE = 256
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    CWH = C * H * W
    BLOCK_CW = C * W_TILE
    grid = (B, H, W // W_TILE)
    _max_log2_kernel[grid](x, out, C, H, W, CWH,
                           BLOCK_CW=BLOCK_CW, W_TILE=W_TILE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
