import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _view_as_complex_kernel(
    real_ptr,
    imag_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    # Stack real/imag along the last dim (interleaved) then view as complex.
    # For each element i, real goes to out[2*i], imag to out[2*i+1].
    pid = tl.program_id(0)
    start = pid * BLOCK
    for off in range(0, n, BLOCK * tl.num_programs(0)):
        idx = start + off + tl.arange(0, BLOCK)
        mask = idx < n
        r = tl.load(real_ptr + idx, mask=mask)
        im = tl.load(imag_ptr + idx, mask=mask)
        tl.store(out_ptr + idx * 2, r, mask=mask)
        tl.store(out_ptr + idx * 2 + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        x = torch.ceil(x)
        real = self.real
        imag = self.imag
        shape = real.shape
        n = real.numel()
        out = torch.empty(n * 2, device=real.device, dtype=real.dtype)
        BLOCK = 128
        grid = (256,)
        _view_as_complex_kernel[grid](
            real,
            imag,
            out,
            n,
            BLOCK=BLOCK,
        )
        # out is [n, 2] interleaved (real, imag pairs) -> view as complex
        # gives a complex tensor of length n along the last dim.
        complex_tensor = torch.view_as_complex(out.reshape(*shape, 2))
        return complex_tensor
