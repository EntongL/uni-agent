import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X_ptr, OUT_ptr,
    M, N, R,
    BLOCK_SIZE: tl.constexpr,
):
    # OUT is (M*R, N); each output row copies input row (out_row // R).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    in_row = pid_m // R
    x_ptrs = X_ptr + in_row * N + offs_n
    out_ptrs = OUT_ptr + pid_m * N + offs_n
    mask = offs_n < N

    val = tl.load(x_ptrs, mask=mask)
    tl.store(out_ptrs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        r = self.repeat_times
        M = shape[0]
        N = x.numel() // M
        x2 = x.reshape(M, N)

        out = torch.empty((M * r, N), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 64
        grid = (M * r, triton.cdiv(N, BLOCK_SIZE))
        _repeat_interleave_kernel[grid](
            x2, out, M, N, r, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.reshape(shape[0] * r, *shape[1:])


def get_inputs():
    return [torch.randn(4, 3, 64, 64)]


def get_init_inputs():
    return [2]
