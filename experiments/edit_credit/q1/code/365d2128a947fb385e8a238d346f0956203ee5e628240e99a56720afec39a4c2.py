import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_gather_kernel(X, Y, IDX, total, BLOCK_SIZE: tl.constexpr):
    # X: input  [B, H, W] flattened.  Y: output [B, H, W] flattened.
    # IDX[d]: host-precomputed flat index of the input element that fills
    #         output position d.  Every in-bounds d is gathered and stored
    #         exactly once; masked (out-of-range) lanes are no-ops.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    idx = tl.load(IDX + offs, mask=m)
    val = tl.load(X + idx, mask=m)
    tl.store(Y + offs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])

        # out[b, h, w] = x[(b - s0) % B, (h - s1) % H, w]   (torch.roll dims=(0,1))
        # Host-precomputed per-element source index; the kernel only does a
        # masked gather from this contiguous index tensor plus a masked store,
        # so no gather index arithmetic runs inside the NPU kernel.
        b = torch.arange(B, device=x.device, dtype=torch.int64)
        h = torch.arange(H, device=x.device, dtype=torch.int64)
        b_src = (b - s0) % B
        h_src = (h - s1) % H
        # row_index[bi, hi] = (b_src[bi]*H + h_src[hi]) * W
        row_index = (b_src[:, None] * H + h_src[None, :]) * W
        # element_index[bi, hi, wi] = row_index[bi, hi]  (same for all wi)
        element_index = row_index[:, :, None].expand(B, H, W).reshape(-1)

        y = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_gather_kernel[grid](x, y, element_index, total,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return y
