import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(X, Y, Out, M, N, input_size, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x, y have shape (M, N). sum along dim=input_size.
    # input_size == 0 -> result shape (N,), reduce over M
    # input_size == 1 -> result shape (M,), reduce over N
    pid = tl.program_id(0)
    if input_size == 1:
        # reduce over N, output has M rows
        row = pid
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        x = tl.load(X + row * N + offs_n, mask=mask_n, other=0.0)
        y = tl.load(Y + row * N + offs_n, mask=mask_n, other=0.0)
        eq = (x == y).to(Out.dtype.element_ty)
        result = tl.sum(eq, axis=0)
        tl.store(Out + row, result)
    else:
        # reduce over M, output has N cols
        col = pid
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        x = tl.load(X + offs_m * N + col, mask=mask_m, other=0.0)
        y = tl.load(Y + offs_m * N + col, mask=mask_m, other=0.0)
        eq = (x == y).to(Out.dtype.element_ty)
        result = tl.sum(eq, axis=0)
        tl.store(Out + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        # 2D input (M, N)
        M, N = shape[0], shape[1]
        if self.input_size == 1:
            out_shape = (M,)
            grid = (M,)
            BLOCK_M = 16
            BLOCK_N = triton.next_power_of_2(N)
        else:
            out_shape = (N,)
            grid = (N,)
            BLOCK_M = triton.next_power_of_2(M)
            BLOCK_N = 16
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        _eq_sum_kernel[grid](x, y, out, M, N, self.input_size,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
