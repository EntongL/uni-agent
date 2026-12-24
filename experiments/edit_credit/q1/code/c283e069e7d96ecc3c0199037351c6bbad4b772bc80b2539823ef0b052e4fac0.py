import torch
import triton
import triton.language as tl


@triton.jit
def _log2_relu_scalar_kernel(
    x_ptr,
    out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.log2(x)
    # torch.maximum(y, 0.0): elementwise max with scalar 0.0 in x's dtype.
    zero = tl.full((BLOCK_SIZE,), 0.0, dtype=y.dtype)
    y = tl.maximum(y, zero)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        if numel == 0:
            return out
        BLOCK_SIZE = 16
        # grid bounded so it never exceeds hardware program limits for tiny tensors.
        nprog = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        # Keep grid within sane range; single program loops if numel small.
        _log2_relu_scalar_kernel[(nprog,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
