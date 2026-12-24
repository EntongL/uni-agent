import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for m0 in range(0, M, BLOCK_M):
        offs_m2 = m0 + offs_m
        mask_m2 = offs_m2 < M
        x = tl.load(x_ptr + offs_m2[:, None] * N + offs_n[None, :], mask=mask_m2[:, None] & mask_n[None, :], other=0.0)
        y = tl.load(y_ptr + offs_m2[:, None] * N + offs_n[None, :], mask=mask_m2[:, None] & mask_n[None, :], other=0.0)
        eq = (x == y).to(tl.int32)
        acc += tl.sum(eq, axis=0)

    tl.store(out_ptr + offs_n, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(N, device=x.device, dtype=torch.int32)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _eq_sum_kernel[grid](x, y, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return [0]
