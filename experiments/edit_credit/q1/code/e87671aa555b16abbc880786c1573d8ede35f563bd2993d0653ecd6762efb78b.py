import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_dim0_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program handles a tile of columns (BLOCK_N) and loops over all rows (M).
    # out shape is (N,); we sum over dim 0 (rows).
    pid_n = tl.program_id(0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)

    mask_n = offs_n < N
    n_mask = mask_n[:, None]  # (1, BLOCK_N)

    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for m0 in range(0, M, BLOCK_M):
        cur_m = m0 + offs_m
        m_mask = cur_m < M
        mask = m_mask[:, None] & mask_n[None, :]

        x = tl.load(x_ptr + cur_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        y = tl.load(y_ptr + cur_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

        eq = (x == y).to(tl.int32)
        acc += tl.sum(eq, axis=0)

    tl.store(out_ptr + offs_n, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty((N,), device=x.device, dtype=torch.int64)

        BLOCK_N = 128
        BLOCK_M = 16

        grid = (triton.cdiv(N, BLOCK_N),)
        _eq_sum_dim0_kernel[grid](x, y, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return [0]
