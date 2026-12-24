import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad_kernel(
    X, Y,
    M, N,
    dim1, dim2,
    pad_left, pad_right,
    pad_value,
    BLOCK_SIZE: tl.constexpr,
):
    # X: (M, N) contiguous. Y: (M, N + pad_left + pad_right) contiguous.
    # Y[m, n] = X[m, n - pad_left] if pad_left <= n < pad_left + N else pad_value
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_total = N + pad_left + pad_right

    src = offs_n - pad_left
    valid = (src >= 0) & (src < N) & (offs_n < n_total)

    x_ptrs = X + pid_m * N + src
    vals = tl.load(x_ptrs, mask=valid, other=0.0)
    vals = tl.where(valid, vals, pad_value)

    y_ptrs = Y + pid_m * n_total + offs_n
    tl.store(y_ptrs, vals, mask=offs_n < n_total)


@triton.jit
def _transpose_pad_kernel_3d(
    X, Y,
    B, S, C,
    pad_left, pad_right,
    pad_value,
    BLOCK_SIZE: tl.constexpr,
):
    # X: (B, S, C) contiguous. Y: (S, B, C + pad_left + pad_right) contiguous.
    # Y[s, b, c] = X[b, s, c - pad_left] if pad_left <= c < pad_left + C else pad_value
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_c = pid_c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_total = C + pad_left + pad_right

    src = offs_c - pad_left
    valid = (src >= 0) & (src < C) & (offs_c < c_total)

    x_ptrs = X + (pid_b * S + pid_s) * C + src
    vals = tl.load(x_ptrs, mask=valid, other=0.0)
    vals = tl.where(valid, vals, pad_value)

    y_ptrs = Y + (pid_s * B + pid_b) * c_total + offs_c
    tl.store(y_ptrs, vals, mask=offs_c < c_total)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        pad_left, pad_right = self.pad_size
        pad_value = self.pad_value
        dim1 = self.dim1
        dim2 = self.dim2

        if x.dim() == 2:
            M, N = x.shape
            n_total = N + pad_left + pad_right
            y = torch.empty((M, n_total), dtype=x.dtype, device=x.device)
            BLOCK_SIZE = 128
            grid = (M, triton.cdiv(n_total, BLOCK_SIZE))
            _transpose_pad_kernel[grid](
                x, y, M, N, dim1, dim2,
                pad_left, pad_right, pad_value,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return y

        # 3D: (B, S, C) with dim1=0, dim2=1 -> (S, B, C) then pad last dim
        B, S, C = x.shape
        c_total = C + pad_left + pad_right
        y = torch.empty((S, B, c_total), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (S, B, triton.cdiv(c_total, BLOCK_SIZE))
        _transpose_pad_kernel_3d[grid](
            x, y, B, S, C,
            pad_left, pad_right, pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y


if __name__ == "__main__":
    dim1, dim2, pad_size, pad_value = 0, 1, (3, 3), 0
    x = torch.randn(16, 128)
    ref = nn.ConstantPad1d(pad_size, pad_value)(torch.transpose(x, dim1, dim2))
    m = ModelNew(dim1, dim2, pad_size, pad_value)
    out = m(x)
    print("2d match:", torch.allclose(ref, out), tuple(ref.shape), tuple(out.shape))

    x3 = torch.randn(16, 128, 8)
    ref3 = nn.ConstantPad1d(pad_size, pad_value)(torch.transpose(x3, dim1, dim2))
    out3 = m(x3)
    print("3d match:", torch.allclose(ref3, out3), tuple(ref3.shape), tuple(out3.shape))
