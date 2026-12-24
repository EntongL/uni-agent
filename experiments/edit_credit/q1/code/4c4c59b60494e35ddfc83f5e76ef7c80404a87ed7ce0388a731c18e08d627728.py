import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_row(X, OUT, H, W, N,
                  BLOCK_W: tl.constexpr):
    # one program per (b, h) row: acc[w] = max over n of x[b, n, h, w]
    b = tl.program_id(0)
    h = tl.program_id(1)
    col = tl.arange(0, BLOCK_W)
    mask = col < W
    base = (b * H + h) * W
    acc = tl.load(X + base + col, mask=mask, other=float("-inf"))
    for n in tl.range(1, N):
        v = tl.load(X + base + n * (H * W) + col, mask=mask, other=float("-inf"))
        acc = tl.maximum(acc, v)
    out = tl.log2(acc)
    tl.store(OUT + base + col, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(W)
        # grid = (B, H) -> total B*H programs (well under 65535 for realistic shapes)
        _max_log2_row[(B, H)](x, out, H, W, N, BLOCK_W=BLOCK_W)
        return out
