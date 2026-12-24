import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(
    base_ptr,   # float32 view of the complex64 storage (n*2 elements)
    out_ptr,    # float32 output (n*2 elements)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # complex64 element i is laid out as [real_i, imag_i] in the float32 buffer.
    re = tl.load(base_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(base_ptr + 2 * offs + 1, mask=mask, other=0.0)

    e = tl.exp(re)
    cosv = tl.cos(im)
    sinv = tl.sin(im)

    real_out = e * cosv
    imag_out = e * sinv

    # output layout: [..., 2] -> offset = idx * 2 + {0,1}
    tl.store(out_ptr + 2 * offs, real_out, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, imag_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        n = x.numel()
        out = torch.empty(orig_shape + (2,), dtype=torch.float32, device=x.device)
        # View the complex64 storage as float32 (n*2 elements) so Triton receives
        # a plain float32 pointer; real/imag are separated by a +1 stride-2 offset.
        base = torch.as_strided(x, (2 * n,), (1,))
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](base, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
