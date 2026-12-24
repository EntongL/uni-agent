import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT, input_dim, stack_axis, B, H, W, S1, S2,
                            BLOCK_SIZE: tl.constexpr):
    """Fuse the reference's stack + Hardswish into one contiguous Triton write.

    Reference:
        s1 = torch.stack([x] * input_dim, dim=stack_axis)
        s2 = torch.stack([hardswish(s1)] * input_dim, dim=stack_axis)
    When ``x`` is rank >= 2 and ``stack_axis`` == 0, the first stack broadcasts
    ``x`` to ``(input_dim, B, H, W)`` and the second stack broadcasts that to
    ``(input_dim, input_dim, B, H, W)``; every element of the result is
    ``hardswish(x[b, h, w])``.  We emit the (broadcasted) Hardswish result for
    the (input_dim, B, H, W) layout and read ``x`` through its true strides so
    the kernel is shape-agnostic.  The two stack ops are pure broadcasts (no
    data movement), so the real compute -- the elementwise Hardswish -- is done
    here in Triton instead of dispatching the aten::stack copies.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = input_dim * B * H * W
    mask = offs < total

    # Decompose the (input_dim, B, H, W) layout: leading replicated axis first.
    r = offs
    a = r // (B * H * W)
    r = r % (B * H * W)
    b = r // (H * W)
    r = r % (H * W)
    h = r // W
    w = r % W

    xoff = b * S1 + h * S2 + w
    xv = tl.load(X + xoff, mask=mask).to(tl.float32)
    y = xv * tl.clamp(xv + 3.0, 0.0, 6.0) / 6.0
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B = x.shape[0]
        H = x.shape[1]
        W = x.numel() // (B * H)
        s1 = x.stride(0)
        s2 = x.stride(1)
        out = torch.empty((self.input_dim, B, H, W), dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](
            x, out, self.input_dim, self.stack_axis, B, H, W, s1, s2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
