import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    M,          # number of rows in dim=input_size (16)
    N,          # number of columns (128)
    multiplier,
    R: tl.constexpr,          # repeat_times (5)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # load a tile of x (M x N) and multiply by the scalar
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    x = x * multiplier

    # write each row R times consecutively into the output
    for r in tl.static_range(R):
        out_row = offs_m * R + r
        tl.store(
            out_ptr + out_row[:, None] * N + offs_n[None, :],
            x,
            mask=mask2d,
        )


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = shape[self.input_size]
        N = x.numel() // M
        R = self.repeat_times

        out = torch.empty(shape[: self.input_size] + [M * R] + shape[self.input_size + 1:],
                          dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _mul_repeat_interleave_kernel[grid](
            x, out, M, N, self.multiplier,
            R=R,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
