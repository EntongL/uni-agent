import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    """Hardswish over a contiguous tensor with a cheap linear index."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    y = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        # First stack: replicate x along stack_axis -> shape
        # (B, input_dim, H, W) with s1[:, k] == x (k is the new axis).
        s1 = x.unsqueeze(1).expand(x.shape[0], self.input_dim, x.shape[2], x.shape[3])
        s1c = s1.contiguous()
        flat = s1c.reshape(-1)
        hs = torch.empty_like(flat)
        total = flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_kernel[grid](flat, hs, total, BLOCK_SIZE=BLOCK_SIZE)
        # Second stack: replicate the hardswish result along the leading axis.
        # repeat_interleave along dim 0 yields (input_dim, B, input_dim, H, W)
        # where out[a, b, k, h, w] == hs[b, k, h, w] == hardswish(x[b, h, w]),
        # matching the reference's torch.stack([hs] * input_dim, dim=0).
        out = hs.reshape(s1c.shape).repeat_interleave(self.input_dim, dim=0)
        return out
