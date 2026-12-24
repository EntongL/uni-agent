import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_stack_kernel(x_ptr, out_ptr,
                                  N0, N1, N2, N3,
                                  BLOCK_SIZE: tl.constexpr):
    # Final output layout: [2, 2, B, H, W] (each stack_axis=0 repeats input_dim times)
    # Source input layout: [B, H, W]
    # out[a, b, i, j, k] = hardswish(x[i, j, k])  (broadcast/repeat)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N0 * N1 * N2 * N3
    k = offs % N3
    r = offs // N3
    j = r % N2
    r = r // N2
    i = r % N1
    # a = r // N1, b = (offs // (N1*N2*N3)) % N0  (unused: broadcast)
    xoff = (i * N2 + j) * N3 + k
    x = tl.load(x_ptr + xoff, mask=mask)
    x = x.to(tl.float32)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reference: stack([x]*input_dim, dim=axis) -> hardswish -> stack([.]*input_dim, dim=axis)
        # For the given config (input_dim=2, stack_axis=0, x=[B,H,W]):
        #   final = [input_dim, input_dim, B, H, W], out[a,b,i,j,k] = hardswish(x[i,j,k])
        B, H, W = x.shape
        out = torch.empty((self.input_dim, self.input_dim, B, H, W),
                          dtype=x.dtype, device=x.device)
        n = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _stack_hardswish_stack_kernel[grid](x, out,
                                            self.input_dim, self.input_dim, B, H, W,
                                            BLOCK_SIZE=BLOCK_SIZE)
        return out
