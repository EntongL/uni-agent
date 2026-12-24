import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, C, BLOCK: tl.constexpr):
    # Each program handles one output row: fixed (b, h, w), all channels c.
    # Layout (B, C, H, W) contiguous -> stride_c = H*W, row = (b*H+h)*W + w
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    x = tl.load(X + row * C + offs, mask=mask, other=0.0)
    acc = tl.cumsum(x, axis=0)
    y = acc * tl.sigmoid(acc)
    tl.store(Out + row * C + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        rows = B * H * W
        grid = (rows,)
        _cumsum_mish_kernel[grid](x, out, C, BLOCK=16)
        return out
