import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tril_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    xmask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptrs, mask=xmask, other=0.0)

    isneginf = (x == float("-inf")).to(tl.int8)

    # lower triangle: row index >= col index
    tril_mask = (offs_m[:, None] >= offs_n[None, :]).to(tl.int8)

    result = isneginf * tril_mask

    o_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, result.to(tl.uint8), mask=xmask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isneginf_tril_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(10, 10)]


def get_init_inputs():
    return [get_inputs()[0].shape]
