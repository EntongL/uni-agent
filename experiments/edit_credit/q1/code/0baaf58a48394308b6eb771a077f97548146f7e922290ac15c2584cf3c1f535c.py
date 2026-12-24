import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _view_as_complex_kernel(real_ptr, imag_ptr, out_ptr, n_elements,
                             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        real = tl.load(real_ptr + offs, mask=mask)
        imag = tl.load(imag_ptr + offs, mask=mask)
        # Interleave real/imag so the buffer reinterprets as complex64
        # (lower 32 bits = real, upper 32 bits = imag).
        tl.store(out_ptr + offs * 2, real, mask=mask)
        tl.store(out_ptr + offs * 2 + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        n_elements = self.real.numel()
        real_flat = self.real.reshape(-1)
        imag_flat = self.imag.reshape(-1)
        buf = torch.empty(2 * n_elements, device=self.real.device,
                          dtype=torch.float32)
        BLOCK = 1024
        _view_as_complex_kernel[(256,)](
            real_flat, imag_flat, buf, n_elements,
            BLOCK=BLOCK,
        )
        complex_tensor = buf.view(torch.complex64)
        return complex_tensor.reshape(self.real.shape)
