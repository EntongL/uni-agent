import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)  (half-angle, valid on [-1, 1],
    # exact at x = 1, no branch).  This build exposes no tl.acos / tl.atan /
    # tl.atan2, so the two-argument atan2 is routed through inline asm.
    one = tl.full((), 1.0, dtype=x.dtype)
    s = tl.sqrt(tl.maximum(one - x * x, 0.0))
    c = one + x
    a2 = tl.inline_asm_elementwise(
        asm="atan2.approx.f32 $0, $1, $2;",
        constraints="=r,r,r",
        args=[s, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    y = tl.log2(2.0 * a2)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_log2_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
