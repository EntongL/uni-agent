import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, Out,
                    B, H, W, H2, W2,
                    PADVAL,
                    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X: (B, 1, H, W) -> Out: (B, 1, H2, W2) with H2=H+4, W2=W+4
    # Operator: ConstantPad2d((2,2,2,2), value=PADVAL) then torch.flip(..., [0, 1]).
    #
    # Mapping (verified against reference numerically on CPU):
    #   flip(padded, [0,1]) flips BATCH (dim0) and CHANNEL (dim1, size1 -> no-op).
    #   Height (dim2) and Width (dim3) are NOT flipped.
    #   out[i,0,j,k] = padded[B-1-i, 0, j, k]
    #   padded[b,0,r,c] = x[b,0,r-2,c-2]   when 2<=r<=H+1 and 2<=c<=W+1
    #                          = PADVAL     otherwise
    #   => out[i,0,j,k] = x[B-1-i, 0, j-2, k-2]
    #      valid when 2<=j<=H+1 and 2<=k<=W+1  (i.e. 0<=j-2<H and 0<=k-2<W)
    #      else PADVAL
    i = tl.program_id(0)   # output batch index (constant per program)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    oh = ph * BLOCK_H + tl.arange(0, BLOCK_H)   # output row j  (0..H2-1, partial last tile)
    ow = pw * BLOCK_W + tl.arange(0, BLOCK_W)   # output col k  (0..W2-1, partial last tile)

    # output-boundary mask (partial last tile exceeds H2/W2)
    ob_ok = (oh[:, None] < H2) & (ow[None, :] < W2)

    sb = B - 1 - i            # source batch index: scalar, constant per program
    sj = oh - 2               # source height (unflipped): shape [BLOCK_H]
    sk = ow - 2               # source width (unflipped): shape [BLOCK_W]

    # source-in-bounds broadcast masks -> shape [BLOCK_H, BLOCK_W]
    h_ok = (sj[:, None] >= 0) & (sj[:, None] < H)
    w_ok = (sk[None, :] >= 0) & (sk[None, :] < W)
    valid = ob_ok & h_ok & w_ok

    # X is (B,1,H,W) contiguous; batch stride = H*W, channel stride = H*W (C=1),
    # height stride = W, width stride = 1.
    src_off = sb * (H * W) + sj[:, None] * W + sk[None, :]
    val = tl.load(X + src_off, mask=valid, other=PADVAL)

    # out[i,0,j,k] offset: batch stride = H2*W2 (C=1), height stride = W2, width = 1.
    out_off = i * (H2 * W2) + oh[:, None] * W2 + ow[None, :]
    tl.store(Out + out_off, val, mask=ob_ok)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        H2 = H + 4
        W2 = W + 4
        out = torch.empty((B, 1, H2, W2), dtype=x.dtype, device=x.device)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H2, BLOCK_H), triton.cdiv(W2, BLOCK_W))
        _padflip_kernel[grid](x, out, B, H, W, H2, W2, float(self.padding_value),
                              BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out


# reference metadata
batch_size = 16
height = 256
width = 256
padding_value = 0.0


def get_inputs():
    x = torch.randn(batch_size, 1, height, width)
    return [x]


def get_init_inputs():
    return [padding_value]
