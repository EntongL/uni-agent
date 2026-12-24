import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr,
                   M, N,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=m_mask[:, None] & n_mask[None, :], other=0.0)
        y = tl.load(y_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=m_mask[:, None] & n_mask[None, :], other=0.0)
        eq = (x == y).to(tl.int32)
        acc += tl.sum(eq, axis=0)
    tl.store(out_ptr + offs_n, acc, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous() and y.is_contiguous()
        M, N = x.shape
        out = torch.empty((N,), device=x.device, dtype=torch.int64)
        BLOCK_N = 128
        BLOCK_M = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _eq_sum_kernel[grid](x, y, out, M, N,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
