import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    x_ptr, y_ptr, out_ptr,
    N,          # number of output columns (elements per row)
    K,          # reduction length (number of rows)
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N

    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        n = n0 + tl.arange(0, BLOCK_N)
        k = k0 + tl.arange(0, BLOCK_K)
        mask = (n[None, :] < N) & (k[:, None] < K)
        x = tl.load(x_ptr + k[:, None] * N + n[None, :], mask=mask, other=0.0)
        y = tl.load(y_ptr + k[:, None] * N + n[None, :], mask=mask, other=0.0)
        eq = (x == y).to(tl.int32)
        acc += tl.sum(eq, axis=0)

    on = n0 + tl.arange(0, BLOCK_N)
    tl.store(out_ptr + on, acc, mask=on < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        N, K = x.shape[1], x.shape[0]
        out = torch.empty(N, device=x.device, dtype=torch.int32)
        BLOCK_N = 128
        BLOCK_K = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _eq_sum_kernel[grid](x, y, out, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
