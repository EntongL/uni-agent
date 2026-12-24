import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out,
                      B, N,
                      BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x_ptrs = X + pid_b * N * N + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < N) & (offs_n[None, :] < N)
    tril_mask = offs_m[:, None] >= offs_n[None, :]

    x = tl.load(x_ptrs, mask=mask & tril_mask, other=0.0)
    sgn = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    tl.store(Out + pid_b * N * N + offs_m[:, None] * N + offs_n[None, :],
             sgn, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, N, _ = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE), B)
        _tril_sign_kernel[grid](x, out, B, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
