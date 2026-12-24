import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    N, M, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out has shape (M, N): out[i, j] = (x[j] in values)
    # grid_x from torch.meshgrid(x, y) is x broadcast across rows, so every
    # row is identical.
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    xv = tl.load(x_ptr + offs_n, mask=mask_n, other=0)  # (BLOCK_N,)

    # acc[i, k] = (xv[i] == values[k])
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.int1)
    for k in range(0, K):
        kv = tl.load(values_ptr + k)
        acc = acc | (xv[:, None] == kv)
    # reduce over k -> (BLOCK_N,)
    res = tl.max(acc.to(tl.int32), axis=1).to(tl.int1)

    for m in range(0, M):
        tl.store(out_ptr + m * N + offs_n, res, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        values = values.contiguous()
        N = x.numel()
        M = y.numel()
        K = values.numel()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        if N == 0 or M == 0:
            return out
        BLOCK_N = triton.next_power_of_2(max(1, N))
        BLOCK_K = triton.next_power_of_2(max(1, K))
        grid = (triton.cdiv(N, BLOCK_N),)
        _meshgrid_isin_kernel[grid](x, values, out, N, M, K,
                                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
