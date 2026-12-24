import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_dim1_tanh_kernel(x_ptr, out_ptr,
                             N, H, W,
                             BLOCK: tl.constexpr):
    # One program per (batch b, height h, width-tile).
    # Reference: x = torch.argmax(x, dim=1, keepdim=True); x = nn.Tanh()(x)
    # x has shape (N, 1, H, W). argmax over dim=1 (size 1) -> index 0, keepdim
    # -> (N, 1, H, W). Then tanh(0) = 0 everywhere.
    # Real reduction over the reduction dim (dim=1, size 1) in Triton, then tanh.
    b = tl.program_id(0)
    h = tl.program_id(1)
    wt = tl.program_id(2)

    w = wt * BLOCK + tl.arange(0, BLOCK)
    wmask = w < W

    hw = H * W
    outer = N * H * W  # elements before a given (b, h, w) column block

    # Reduction axis = dim=1, size C=1. Loop k over C (here C=1).
    k = tl.arange(0, 1)
    # pointer [k, w] for element (b, k, h, w): b*outer + k*(H*W) + h*W + w
    ptrs = x_ptr + (b * outer + h * W + w)[None, :] + k[:, None] * (H * W)
    mask = wmask[None, :] & (k[:, None] < 1)

    vals = tl.load(ptrs, mask=mask, other=float("-inf"))

    maxval = tl.max(vals, axis=0)
    eq = (vals == maxval[None, :]) & mask
    kidx = tl.where(eq, k[:, None], 1)
    first_k = tl.min(kidx, axis=0)  # argmax index over dim=1

    # tanh(x) = 2*sigmoid(2x) - 1
    idx_f = first_k.to(tl.float32)
    sig = tl.sigmoid(2.0 * idx_f)
    out = 2.0 * sig - 1.0
    out = out.to(out_ptr.dtype.element_ty)

    optr = out_ptr + b * outer + h * W + w
    tl.store(optr, out, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N, C, H, W = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((N, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK = 128
        grid = (N, H, triton.cdiv(W, BLOCK))
        _argmax_dim1_tanh_kernel[grid](x, out, N, H, W, BLOCK=BLOCK)
        return out
