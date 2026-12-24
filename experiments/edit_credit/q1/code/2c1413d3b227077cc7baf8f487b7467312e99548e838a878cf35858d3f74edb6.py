import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, B, C, H, W, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    if pid < B * C:
        b = pid // C
        c = pid % C
        base = (b * C + c) * H * W
        w = tl.arange(0, BLOCK_W)
        wmask = w < W
        # wrap row: output h=0 uses input row H-1
        cur0 = tl.load(X + base + (H - 1) * W + w, mask=wmask, other=0)
        prev0 = tl.load(X + base + (H - 1) * W + w, mask=wmask, other=0)
        tl.store(Out + b * H * W * C + w * C + c, cur0 ^ prev0, mask=wmask)
        # remaining rows: output h uses input row h-1
        for h in range(1, H):
            cur = tl.load(X + base + h * W + w, mask=wmask, other=0)
            prev = tl.load(X + base + (h - 1) * W + w, mask=wmask, other=0)
            tl.store(Out + b * H * W * C + h * W * C + w * C + c, cur ^ prev, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (B * C,)
        _permute_xor_kernel[grid](x, out, B, C, H, W, BLOCK_W=256)
        return out
