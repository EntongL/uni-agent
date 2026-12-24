import torch
import triton
import triton.language as tl


@triton.jit
def _neg_cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (M, N). out[i, j] = sum_{k=0..i} (-x[k, j])
    # Each program handles a column block of N and iterates over M rows.
    n_start = tl.program_id(0) * BLOCK_N
    n_off = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, M):
        row = tl.load(x_ptr + i * N + n_off, mask=n_mask, other=0.0)
        acc += -row
        tl.store(out_ptr + i * N + n_off, acc, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _neg_cumsum_kernel[grid](x, out, M, N, BLOCK_M=1, BLOCK_N=BLOCK_N)
        return out
