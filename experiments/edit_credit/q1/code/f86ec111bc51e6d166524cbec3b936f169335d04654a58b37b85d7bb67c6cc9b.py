import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xbase = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    ybase = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    xv = tl.load(xbase, mask=mask, other=0.0)
    yv = tl.load(ybase, mask=mask, other=0.0)

    eq = (xv == yv).to(tl.int32)
    s = tl.sum(eq, axis=0)  # shape (BLOCK_N,)

    out_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.atomic_add(out_ptr + out_off, s, mask=out_off < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.zeros((N,), dtype=torch.int32, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _eq_sum_kernel[grid](x, y, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return [0]
