import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow2_complex_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # x_ptr / out_ptr point to float32 views of complex64 tensors.
    # Each complex element occupies 2 consecutive float32 values (real, imag).
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, n_elements, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        base = offs * 2
        re = tl.load(x_ptr + base, mask=mask, other=0.0)
        im = tl.load(x_ptr + base + 1, mask=mask, other=0.0)
        # (a + bi)^2 = (a^2 - b^2) + (2ab)i
        out_re = re * re - im * im
        out_im = 2.0 * re * im
        tl.store(out_ptr + base, out_re, mask=mask)
        tl.store(out_ptr + base + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor):
        super().__init__()
        self.tensor = tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_complex = torch.is_complex(self.tensor)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1
        grid = (256,)
        _pow2_complex_kernel[grid](
            x.view(torch.float32), out.view(torch.float32), n_elements, BLOCK=BLOCK
        )
        return out, is_complex
