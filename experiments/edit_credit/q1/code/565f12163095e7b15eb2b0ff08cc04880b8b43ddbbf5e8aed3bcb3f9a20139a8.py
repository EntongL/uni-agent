import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _view_as_complex_kernel(real_ptr, imag_ptr, out_ptr, n_elements,
                            BLOCK: tl.constexpr):
    # real/imag: shape (B, H, W) -> n_elements each
    # out: shape (B, H, W, 2), interleaved [re, im] per element
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        re = tl.load(real_ptr + offs, mask=mask)
        im = tl.load(imag_ptr + offs, mask=mask)
        out_base = offs * 2
        tl.store(out_ptr + out_base, re, mask=mask)
        tl.store(out_ptr + out_base + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        B, H, W = self.real.shape
        n_elements = B * H * W
        # real buffer with the exact memory layout of view_as_complex output
        # (B, H, W, 2) interleaved -> complex (B, H, W)
        out = torch.empty((B, H, W, 2), dtype=torch.float32,
                          device=self.real.device)
        BLOCK = 256
        grid = (256,)
        _view_as_complex_kernel[grid](
            self.real, self.imag, out, n_elements,
            BLOCK=BLOCK, num_warps=4,
        )
        return out.view(torch.complex64).view(B, H, W)
