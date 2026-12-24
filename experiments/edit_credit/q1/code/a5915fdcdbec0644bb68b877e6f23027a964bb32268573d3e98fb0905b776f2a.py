import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _complex_pack_kernel(
    real_ptr,
    imag_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid, n, nprog):
        idx = tl.arange(0, BLOCK)
        mask = idx < n
        re = tl.load(real_ptr + offset + idx, mask=mask)
        im = tl.load(imag_ptr + offset + idx, mask=mask)
        tl.store(out_ptr + (offset + idx) * 2, re, mask=mask)
        tl.store(out_ptr + (offset + idx) * 2 + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        flat_real = self.real.reshape(-1)
        flat_imag = self.imag.reshape(-1)
        n = flat_real.numel()
        buf = torch.empty(n * 2, device=flat_real.device, dtype=flat_real.dtype)
        BLOCK = 1024
        grid = (256,)
        _complex_pack_kernel[grid](
            flat_real,
            flat_imag,
            buf,
            n,
            BLOCK=BLOCK,
            num_warps=4,
        )
        out = buf.view(torch.complex64)
        return out.reshape(self.real.shape)
