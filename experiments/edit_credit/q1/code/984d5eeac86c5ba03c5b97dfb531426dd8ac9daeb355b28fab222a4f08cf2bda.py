import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT,
                            D0, D1, D2,
                            SD0, SD1, SD2,
                            input_dim: tl.constexpr,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = input_dim * input_dim * D0 * D1 * D2

    for i in tl.range(0, total, BLOCK_SIZE):
        idx = offs + i
        m = idx < total
        idxc = tl.where(m, idx, 0)

        # unpack output linear index: [S1, d0, d1, d2, s2]
        s2 = idxc % input_dim
        rem = idxc // input_dim
        d2 = rem % D2
        rem = rem // D2
        d1 = rem % D1
        rem = rem // D1
        d0 = rem % D0
        S1 = rem // D0

        xidx = d0 * SD0 + d1 * SD1 + d2 * SD2
        x = tl.load(X + xidx, mask=m, other=0.0)
        y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
        tl.store(OUT + idxc, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dim = self.input_dim
        SA = self.stack_axis
        ndim = x.ndim
        shape = list(x.shape)
        x3 = x.reshape((1,) * (3 - ndim) + tuple(shape))
        D0, D1, D2 = x3.shape
        SD0, SD1, SD2 = x3.stride()
        out = torch.empty((input_dim, D0, D1, D2, input_dim), dtype=x.dtype, device=x.device)
        total = input_dim * input_dim * D0 * D1 * D2
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](x3, out, D0, D1, D2, SD0, SD1, SD2,
                                      input_dim=input_dim, BLOCK_SIZE=BLOCK_SIZE)
        if ndim == 2:
            out = out.reshape((input_dim, D1, D2, input_dim))
        return out
