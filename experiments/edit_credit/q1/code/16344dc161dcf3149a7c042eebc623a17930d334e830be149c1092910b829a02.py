import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one output row i.
    i = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_SIZE)
    # output[i, j] = x[N-1-i, N-1-j] if j >= i else 0
    src_i = N - 1 - i
    src_j = N - 1 - offs_j
    mask_j = offs_j < N
    # load x[src_i, src_j]
    xval = tl.load(X + src_i * N + src_j, mask=mask_j, other=0.0)
    # condition j >= i
    cond = (offs_j >= i) & mask_j
    outval = tl.where(cond, xval, 0.0)
    tl.store(OUT + i * N + offs_j, outval, mask=mask_j)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tril_flip_kernel[(N,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
