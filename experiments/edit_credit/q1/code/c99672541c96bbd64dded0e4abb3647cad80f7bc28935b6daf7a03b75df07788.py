import torch
import triton
import triton.language as tl


@triton.jit
def _mul_roll_kernel(X, Out,
                     F, H, W, scale,
                     BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    f = tl.program_id(1)
    blk = tl.program_id(2)
    N = H * W
    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    hw = b * F * N + f * N + offs
    # out[b, f, h, w] = x[b, (f-1) mod F, h, w] * scale
    src_f = f - 1
    src_f = tl.where(src_f < 0, F + src_f, src_f)
    src = b * F * N + src_f * N + offs
    x = tl.load(X + src, mask=mask)
    tl.store(Out + hw, x * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.n_features = n_features

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty_like(x)
        N = H * W
        BLOCK_SIZE = 128
        nblk = triton.cdiv(N, BLOCK_SIZE)
        grid = (B, F, nblk)
        _mul_roll_kernel[grid](x, out, F, H, W, float(self.n_features),
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
