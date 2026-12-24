import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = tl.arange(0, N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=offs_m[:, None] < M)

    keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < M)
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    result = tl.where(keep, sign, 0.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=offs_m[:, None] < M)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, M, N = x.shape
            x2 = x.reshape(B * M, N)
            out2 = out.reshape(B * M, N)
            BLOCK_SIZE = 8
            grid = (triton.cdiv(B * M, BLOCK_SIZE),)
            _tril_sign_kernel[grid](x2, out2, B * M, N, BLOCK_SIZE=BLOCK_SIZE)
        else:
            M, N = x.shape
            BLOCK_SIZE = 8
            grid = (triton.cdiv(M, BLOCK_SIZE),)
            _tril_sign_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
