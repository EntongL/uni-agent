import torch
import triton
import triton.language as tl


@triton.jit
def _tril_ne_kernel(x_ptr, out_ptr, M, N, diagonal, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    keep = (offs_n[None, :] - offs_m[:, None]) <= diagonal
    result = tl.where(keep & (x != 0), 1, 0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super(ModelNew, self).__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 16
        grid = ((M + BLOCK - 1) // BLOCK,)
        _tril_ne_kernel[grid](x, out, M, N, self.diagonal, BLOCK=BLOCK)
        return out
