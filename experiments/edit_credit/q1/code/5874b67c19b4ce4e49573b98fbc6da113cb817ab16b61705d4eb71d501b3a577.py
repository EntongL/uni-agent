import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT, M, N,
                            ROW0_STRIDE, ROW1_STRIDE, COL_STRIDE,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M
    rn = pid_m * BLOCK_N

    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    om = tl.minimum(om, M - 1)
    on = tl.minimum(on, N - 1)

    # source: the (r0, r1) tile repeated across the two stacked dims
    rm1 = (rm // ROW0_STRIDE) * ROW0_STRIDE
    rn1 = (rn // ROW1_STRIDE) * ROW1_STRIDE
    x = tl.load(X + rm1[None, :] * COL_STRIDE + rn1[:, None])
    y = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0
    tl.store(OUT + om[None, :] * N + on[:, None], y)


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
        out_shape = [1] * (d + 2)
        out_shape[self.stack_axis] = n
        out_shape[self.stack_axis + 1] = n
        for i in range(d):
            out_shape[self.stack_axis + 2 + i] = shape[i]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        M = out_shape[0] * out_shape[1]
        N = 1
        for i in range(2, d + 2):
            N *= out_shape[i]
        row0 = out_shape[0]
        row1 = out_shape[1]
        row0_stride = out_shape[1]
        row1_stride = 1
        col_stride = 1

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _hardswish_stack_kernel[grid](x, out, M, N,
                                      row0_stride, row1_stride, col_stride,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
