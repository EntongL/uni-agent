import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, C, ROWS, BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; each loops over row tiles.
    # Each row is one (b, h, w) with all C channels; layout (B, C, H, W).
    num = tl.num_programs(0)
    for row0 in range(tl.program_id(0) * BLOCK, ROWS, num * BLOCK):
        offs_r = row0 + tl.arange(0, BLOCK)
        offs_c = tl.arange(0, 16)
        mask_c = offs_c < C
        mask_r = offs_r < ROWS
        ptr = X + offs_r[:, None] * C + offs_c[None, :]
        x = tl.load(ptr, mask=mask_r[:, None] & mask_c[None, :], other=0.0)
        acc = tl.cumsum(x, axis=1)
        y = acc * tl.sigmoid(acc)
        tl.store(Out + offs_r[:, None] * C + offs_c[None, :], y,
                 mask=mask_r[:, None] & mask_c[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        rows = B * H * W
        _cumsum_mish_kernel[(256,)](x, out, C, rows, BLOCK=64)
        return out
