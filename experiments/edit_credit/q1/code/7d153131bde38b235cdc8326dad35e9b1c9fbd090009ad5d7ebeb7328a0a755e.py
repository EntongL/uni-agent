import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_kernel(
    re_ptr,        # float32* real parts (stride view base)
    out_ptr,       # float32* output
    n_elem,        # number of complex elements
    stride_re,     # stride between consecutive complex elements in the float view (in elems)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem

    # real part at offsets*stride_re, imag part at offsets*stride_re + 1
    re_off = offsets * stride_re
    re_val = tl.load(re_ptr + re_off, mask=mask)
    im_val = tl.load(re_ptr + re_off + 1, mask=mask)

    mag = tl.sqrt(re_val * re_val + im_val * im_val)
    res = tl.exp(mag)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        orig_shape = x.shape
        n_elem = x.numel()

        # complex64 -> underlying float32 view: shape (..., 2) interleaved re,im
        # Flatten complex to 1D of n_elem complex, then float view of 2*n_elem
        x_flat = x.reshape(-1)                       # (n_elem,) complex64
        fview = x_flat.view(torch.float32)           # (2*n_elem,) float32, [re0,im0,re1,im1,...]

        out = torch.empty((n_elem,), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        # re_ptr points to fview[0]; stride between complex elems in float view = 2
        _abs_exp_kernel[grid](fview, out, n_elem, 2, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(orig_shape)
