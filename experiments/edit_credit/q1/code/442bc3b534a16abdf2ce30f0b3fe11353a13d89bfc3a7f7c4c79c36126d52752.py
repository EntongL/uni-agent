import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr,
    values_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    x_val = tl.load(x_ptr + row)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    vals = tl.load(values_ptr + offs_k, mask=mask_k, other=0)
    hit = tl.sum(tl.where(vals == x_val, 1, 0), axis=0) > 0
    offs_n = tl.arange(0, N)
    tl.store(out_ptr + row * N + offs_n, hit.to(out_ptr.dtype.element_ty), mask=offs_n < N)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = y.shape[0]
        K = values.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BLOCK_K = triton.next_power_of_2(max(K, 1))
        _meshgrid_isin_kernel[(M,)](x, values, out, M, N, K, BLOCK_K=BLOCK_K)
        return out
