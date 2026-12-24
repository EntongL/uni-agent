import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for start_m in range(0, M, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask = (offs_m[:, None] < M) & (mask_n[None, :])
        x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask)
        y = tl.load(y_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask)
        eq = (x == y).to(tl.int32)
        acc += tl.sum(eq, axis=0)

    tl.store(out_ptr + offs_n, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert self.input_size == 0, "only reduction over dim 0 is supported"
        M, N = x.shape
        out = torch.empty((N,), dtype=torch.int64, device=x.device)

        BLOCK_N = 128
        BLOCK_M = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _eq_sum_kernel[grid](
            x, y, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
