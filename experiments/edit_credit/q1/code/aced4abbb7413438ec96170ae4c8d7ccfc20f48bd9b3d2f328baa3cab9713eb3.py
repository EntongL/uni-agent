import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, batch_size, N,
                      BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x_ptrs = x_ptr + pid_b * N * N + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs)

    # Keep the strictly-below-diagonal triangle (row > col); zero the diagonal and
    # above-diagonal elements. (Diagonal sign is 0 for any zero value.)
    mask = offs_m[:, None] > offs_n[None, :]
    x = tl.where(mask, x, 0.0)
    # torch.sign: -1 / 0 / +1 (no tl.sign in this runtime).
    s = tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0))

    out_ptrs = out_ptr + pid_b * N * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, s)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        batch_size, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE), batch_size)
        _tril_sign_kernel[grid](x, out, batch_size, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
