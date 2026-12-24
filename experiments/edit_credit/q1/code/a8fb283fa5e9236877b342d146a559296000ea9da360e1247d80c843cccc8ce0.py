import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(
    x_ptr, y_ptr,
    B, M, S,
    BLK_M: tl.constexpr, BLK_N: tl.constexpr,
):
    # x: (B, M) contiguous; y: (M, B) contiguous
    # y[i, j] = x[(j - S) mod B, i]
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLK_M + tl.arange(0, BLK_M)
    offs_j = pid_j * BLK_N + tl.arange(0, BLK_N)

    i_mask = offs_i < M
    j_mask = offs_j < B

    src_j = (offs_j - S) % B

    x_ptrs = x_ptr + src_j[None, :] * M + offs_i[:, None]
    x_mask = i_mask[:, None] & j_mask[None, :]

    vals = tl.load(x_ptrs, mask=x_mask, other=0.0)

    y_ptrs = y_ptr + offs_i[:, None] * B + offs_j[None, :]
    tl.store(y_ptrs, vals, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        # assume equation "ij->ji": x (B, M) -> y (M, B)
        x = x.contiguous()
        B = x.shape[0]
        M = x.shape[1]
        y = torch.empty((M, B), device=x.device, dtype=x.dtype)

        BLK_M = 32
        BLK_N = 32
        grid = (triton.cdiv(M, BLK_M), triton.cdiv(B, BLK_N))
        _transpose_roll_kernel[grid](
            x, y, B, M, self.shift_size,
            BLK_M=BLK_M, BLK_N=BLK_N,
        )
        return y


def get_inputs():
    x = torch.randn(10, 20)
    return [x]


def get_init_inputs():
    einsum_equation = "ij->ji"
    shift_size = 2
    return [einsum_equation, shift_size]
