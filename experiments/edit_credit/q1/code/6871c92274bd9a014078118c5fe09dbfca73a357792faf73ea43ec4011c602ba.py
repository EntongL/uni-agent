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

    # source column in X
    src = offs_n - pad_left
    valid = (src >= 0) & (src < N) & (offs_n < n_total)

    x_ptrs = X + pid_m * N + src
    vals = tl.load(x_ptrs, mask=valid, other=0.0)
    vals = tl.where(valid, vals, pad_value)

    y_ptrs = Y + pid_m * n_total + offs_n
    tl.store(y_ptrs, vals, mask=offs_n < n_total)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        x = torch.transpose(x, self.dim1, self.dim2)
        x = x.contiguous()

        pad_left, pad_right = self.pad_size
        pad_value = self.pad_value

        if x.dim() == 2:
            M, N = x.shape
        else:
            # flatten leading dims into M, keep last dim as N
            M = int(torch.numel(x) // x.shape[-1])
            N = x.shape[-1]
            x = x.reshape(M, N)

        n_total = N + pad_left + pad_right
        y = torch.empty((M, n_total), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(n_total, BLOCK_SIZE))
        _transpose_pad_kernel[grid](
            x, y,
            M, N,
            self.dim1, self.dim2,
            pad_left, pad_right,
            pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if x.dim() == 2:
            return y
        return y.reshape(*x.shape[:-1], n_total)


if __name__ == "__main__":
    # quick self check
    dim1, dim2, pad_size, pad_value = 0, 1, (3, 3), 0
    x = torch.randn(16, 128)
    ref = nn.ConstantPad1d(pad_size, pad_value)(torch.transpose(x, dim1, dim2))
    m = ModelNew(dim1, dim2, pad_size, pad_value)
    out = m(x)
    print("match:", torch.allclose(ref, out), ref.shape, out.shape)
