import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy_kernel(X, Y, IDX, total, BLOCK_SIZE: tl.constexpr):
    # X: input [B, H, W] flattened.  Y: output [B, H, W] flattened.
    # IDX[d] = flat index of the input element that fills output position d.
    #
    # All per-element index arithmetic (the wrap-around / roll mapping) is done
    # once on the host and handed in as a plain int64 data tensor.  The kernel
    # only performs a masked gather from that precomputed index tensor plus a
    # masked scatter store, so every in-bounds output element is written exactly
    # once and no index computation happens at NPU compile time.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    src = tl.load(IDX + offs, mask=m)
    val = tl.load(X + src, mask=m)
    tl.store(Y + offs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])

        # out[b, h, w] = x[(b - s0) % B, (h - s1) % H, w]  (torch.roll dims=(0,1))
        b = torch.arange(B, device=x.device)
        h = torch.arange(H, device=x.device)
        b_src = (b - s0) % B
        h_src = (h - s1) % H
        idx = ((b_src[:, None] * H + h_src[None, :]) * W).reshape(-1)
        idx = torch.cat([idx] * W)

        y = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_copy_kernel[grid](x, y, idx, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
