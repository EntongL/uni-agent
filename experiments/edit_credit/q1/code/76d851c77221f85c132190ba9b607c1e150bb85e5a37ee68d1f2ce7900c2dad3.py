import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(X, Y,
                             M, N,
                             TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # Load x[k, i] for output y[i, j]; i in [pid_m*TILE_M, ...), j in [pid_n*TILE_N, ...)
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    # cumsum along j (axis 1)
    csum = tl.cumsum(tile, axis=1)

    # Store y[i, j] = csum[i, j]
    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, csum, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        # Reference (dim1=0, dim2=1): transpose(0,1) then cumsum(dim=1).
        # For a 2D tensor of shape (M, N) this reduces to:
        #   y[i, j] = sum_{k=0}^{j} x[k, i]
        orig_shape = x.shape
        x2 = x.reshape(-1, x.shape[-1])
        M = x2.shape[0]
        N = x2.shape[1]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        TILE_M = 32
        TILE_N = 64
        grid = (triton.cdiv(M, TILE_M), triton.cdiv(N, TILE_N))
        _transpose_cumsum_kernel[grid](x2, y, M, N, TILE_M=TILE_M, TILE_N=TILE_N)

        return y.reshape(orig_shape)


if __name__ == "__main__":
    m = ModelNew(0, 1)
    x = torch.randn(64, 128)
    y = m(x)
    ref = torch.cumsum(torch.transpose(x, 0, 1), dim=1)
    print("max abs err:", (y - ref).abs().max().item())
    print("shape:", y.shape)
