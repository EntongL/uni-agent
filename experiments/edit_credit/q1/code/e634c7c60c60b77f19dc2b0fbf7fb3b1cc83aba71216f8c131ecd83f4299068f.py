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
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n_tile = N // BLOCK_N
    for t in range(pid, n_tile, num_progs):
        col = t * BLOCK_N
        offs_n = col + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        for i in range(0, M):
            x_val = tl.load(x_ptr + i)
            offs_k = tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            vals = tl.load(values_ptr + offs_k, mask=mask_k, other=0)
            hit = tl.sum(tl.where(vals == x_val, 1, 0), axis=0) > 0
            tl.store(out_ptr + i * N + offs_n, hit.to(out_ptr.dtype.element_ty), mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = y.shape[0]
        K = values.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BLOCK_K = triton.next_power_of_2(max(K, 1))
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        grid = (256,)
        _meshgrid_isin_kernel[grid](x, values, out, M, N, K, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
