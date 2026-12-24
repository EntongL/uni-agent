import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(
    x_ptr,          # complex64 input viewed as raw bytes, shape (B, H, W)
    out_ptr,        # float32 output, shape (B, H, W, 2)
    N,              # total number of complex elements = B*H*W
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # complex64 element occupies 8 bytes; real at byte offset 0, imag at byte offset 4.
    base = offs * 8
    re = tl.load(x_ptr + base, mask=mask)
    im = tl.load(x_ptr + base + 4, mask=mask)

    e = tl.exp(re)
    real_out = e * tl.cos(im)
    imag_out = e * tl.sin(im)

    # output float32: out[offs, 0] = real, out[offs, 1] = imag
    obase = offs * 2
    tl.store(out_ptr + obase, real_out, mask=mask)
    tl.store(out_ptr + obase + 1, imag_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(
            x.shape + (2,), dtype=torch.float32, device=x.device
        )
        # complex64 pointers are not representable in Triton, so pass the raw
        # base address of the contiguous complex tensor as an integer pointer.
        x_raw = x.data_ptr()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x_raw, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
