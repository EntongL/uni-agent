import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.math as tlmath


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, N, C: tl.constexpr):
    # One program per spatial position.  For a fixed position the C channel
    # values are contiguous in memory (x is [B, C, H, W] contiguous), so the
    # dim=1 softmax is exactly a reduction over these C elements.
    p = tl.program_id(0)
    c = tl.arange(0, C)
    offs = p * C + c

    xv = tl.load(x_ptr + offs).to(tl.float32)
    tx = tlmath.tanh(xv)

    # Softmax across channels (dim=1) for this single position.
    mx = tl.max(tx)
    e = tlmath.exp(tx - mx)
    denom = tl.sum(e)
    y = e / denom

    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            B, C, H, W = shape
        else:
            B, C, H, W = 1, shape[0], 1, shape[1]
        N = B * H * W
        out = torch.empty_like(x)
        grid = (N,)
        _tanh_softmax_kernel[grid](x, out, N, C=C)
        return out
