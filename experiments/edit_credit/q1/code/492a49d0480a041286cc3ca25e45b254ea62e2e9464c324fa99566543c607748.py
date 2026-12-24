import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cplx_abs_exp_kernel(
    re_in, im_in, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    re_vals = tl.load(re_in + offs, mask=mask, other=0.0).to(tl.float32)
    im_vals = tl.load(im_in + offs, mask=mask, other=0.0).to(tl.float32)

    # complex modulus |z| = sqrt(re^2 + im^2)
    mod = tl.sqrt(re_vals * re_vals + im_vals * im_vals)
    # elementwise exp on the float32 modulus
    res = tl.exp(mod)

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is complex64: real/imag interleaved (...,2). Reference is exp(abs(x)),
        # abs(complex) = complex modulus sqrt(re^2+im^2) -> real float32, shape == x.shape.
        if x.numel() == 0:
            return torch.empty(x.shape, dtype=torch.float32, device=x.device)

        flat_re = x.real.contiguous().view(-1)
        flat_im = x.imag.contiguous().view(-1)
        n = x.numel()
        out_flat = torch.empty((n,), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = max(1, min(1024, triton.next_power_of_2(n)))
        _cplx_abs_exp_kernel[(n // BLOCK_SIZE + 1,)](
            flat_re, flat_im, out_flat, n, BLOCK_SIZE=BLOCK_SIZE
        )

        return out_flat.view(x.shape)
