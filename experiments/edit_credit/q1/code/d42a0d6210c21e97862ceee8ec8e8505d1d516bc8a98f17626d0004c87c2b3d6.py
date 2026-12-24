import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Elementwise operator (exact match of the reference Model.forward):
#
#     x = torch.ceil(x)
#     x = torch.expm1(x)          # == exp(x) - 1
#
# Implemented with a single fused Triton elementwise kernel: each program owns
# a contiguous power-of-two block of flattened lanes, applies ceil then expm1
# (exp(c) - 1), and stores the result.  All math stays on-device in Triton.
# ---------------------------------------------------------------------------


@triton.jit
def _ceil_expm1_kernel(
    x_ptr,                 # *fp32 input, flattened contiguous
    out_ptr,               # *fp32 output, flattened contiguous
    n_elem,                # total element count
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    xc = tl.load(x_ptr + offs, mask=mask, other=0.0)

    c = tl.ceil(xc)                    # torch.ceil(x)
    r = tl.exp(c) - 1.0                # torch.expm1(c) == exp(c) - 1

    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        # Reference keeps an unused randn Parameter sized tensor_shape; retain
        # attribute parity only -- forward operates on the passed input x.
        self._tensor_shape = tuple(int(d) for d in tensor_shape)

    def forward(self, x):
        xf = x.contiguous()
        xflat = xf.reshape(-1)
        n_elem = xflat.numel()

        out_flat = torch.empty_like(xflat)

        # Elementwise over a flattened view: a power-of-two block of lanes per
        # program, grid derived directly from the element count via cdiv (no
        # host min() wrapper).  Masking makes any trailing partial tile exact,
        # so this tiles correctly for arbitrary shapes while keeping launch
        # overhead minimal for the small operand used here.
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _ceil_expm1_kernel[grid](xflat, out_flat, n_elem, BLOCK_SIZE=BLOCK_SIZE)

        return out_flat.reshape(xf.shape)
