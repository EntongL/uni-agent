import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_1d(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    csum = tl.cumsum(x, axis=0)
    tl.store(y_ptr + offs, csum - 1.0, mask=mask)


@triton.jit
def _cumsum_sub1_rows(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    # one program per row, accumulate along the contiguous (last) dimension
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N
    base = x_ptr + pid_m * N
    ybase = y_ptr + pid_m * N
    x = tl.load(base + offs_n, mask=mask_n, other=0.0)
    csum = tl.cumsum(x, axis=0)
    tl.store(ybase + offs_n, csum - 1.0, mask=mask_n)


@triton.jit
def _cumsum_sub1_cols(x_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # one program per column, accumulate down the (stride-N) dimension
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_SIZE)
    mask_m = offs_m < M
    base = x_ptr + pid_n
    ybase = y_ptr + pid_n
    x = tl.load(base + offs_m * N, mask=mask_m, other=0.0)
    csum = tl.cumsum(x, axis=0)
    tl.store(ybase + offs_m * N, csum - 1.0, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        if x.dim() == 1:
            n = x.numel()
            BLOCK_SIZE = triton.next_power_of_2(max(1, n))
            _cumsum_sub1_1d[(triton.cdiv(n, BLOCK_SIZE),)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        elif x.dim() == 2:
            M, N = x.shape
            if self.dim == 1:
                BLOCK_SIZE = triton.next_power_of_2(max(1, N))
                _cumsum_sub1_rows[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
            else:
                BLOCK_SIZE = triton.next_power_of_2(max(1, M))
                _cumsum_sub1_cols[(N,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        else:
            y = torch.cumsum(x, dim=self.dim, dtype=self.dtype) - 1
        return y
