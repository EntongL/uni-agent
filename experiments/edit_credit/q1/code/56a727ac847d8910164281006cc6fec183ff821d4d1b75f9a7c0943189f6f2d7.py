import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT, N0, N1, N2, N3, K, D0, D1, D2, D3,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    i0 = offs // D0
    r0 = offs % D0
    i1 = r0 // D1
    r1 = r0 % D1
    i2 = r1 // D2
    i3 = r1 % D2
    src = i0 * N0 * N1 * N2 + i1 * N1 * N2 + i2 * N2 + i3
    x = tl.load(X + src, mask=mask)
    y = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0
    o0 = offs // D3
    r3 = offs % D3
    o1 = r3 // D2
    r2 = r3 % D2
    o2 = r2 // D1
    o3 = r2 % D1
    dst = o0 * N3 * N2 * N1 + o1 * N2 * N1 + o2 * N1 + o3
    tl.store(OUT + dst, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.dim()
        shape = list(x.shape)
        n = self.input_dim
        # out shape = (n, n) + original shape, inserted at stack_axis
        out_shape = [1] * (d + 2)
        out_shape[self.stack_axis] = n
        out_shape[self.stack_axis + 1] = n
        for i in range(d):
            out_shape[self.stack_axis + 2 + i] = shape[i]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        # out dims: o0 (outer stack), o1 (inner stack), then original dims
        N0 = out_shape[0]
        N1 = out_shape[1]
        N2 = out_shape[2]
        N3 = out_shape[3]
        D0 = N1 * N2 * N3
        D1 = N2 * N3
        D2 = N3
        D3 = 1
        _hardswish_stack_kernel[grid](x, out, N0, N1, N2, N3, total,
                                      D0, D1, D2, D3, BLOCK_SIZE=BLOCK_SIZE)
        return out
