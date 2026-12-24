import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    K_CONST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * M * N
    mask = offs < total

    # Decompose linear index into (b, m, n)
    n = offs % N
    mn = offs // N
    m = mn % M
    b = mn // M

    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K_CONST):
        xv = tl.load(x_ptr + (b * M + m) * K + k, mask=mask, other=0.0)
        yv = tl.load(y_ptr + (b * K + k) * N + n, mask=mask, other=0.0)
        acc += xv * yv

    acc = acc * acc
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        total = B * M * N
        BLOCK_SIZE = min(triton.next_power_of_2(total), 64)
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _bmm_square_kernel[grid](
            x, y, out,
            B, M, K, N,
            K_CONST=K,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
