import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(X, Y, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # Inclusive scan along the M (row) axis within this block.
    # tl.cumsum(axis=0) gives inclusive prefix sums along axis 0.
    c = tl.cumsum(x, axis=0)

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], c, mask=mask)


@triton.jit
def _cumsum_dim1_kernel(X, Y, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    c = tl.cumsum(x, axis=1)

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        ndim = x.dim()

        if ndim == 2:
            M, N = x.shape
            if self.cumsum_dim == 0:
                BLOCK_M = 16
                BLOCK_N = 32
                grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
                _cumsum_dim0_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            else:
                BLOCK_M = 16
                BLOCK_N = 32
                grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
                _cumsum_dim1_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            # Fallback: reduce to 2D by flattening leading dims, cumsum along the
            # appropriate axis, then reshape back.
            if self.cumsum_dim == 0:
                # cumsum along the very first (outermost) dim
                flat = x.reshape(x.shape[0], -1)
                M, N = flat.shape
                yf = torch.empty_like(flat)
                BLOCK_M = 16
                BLOCK_N = 32
                grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
                _cumsum_dim0_kernel[grid](flat, yf, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
                y = yf.reshape(x.shape)
            else:
                # cumsum along an inner dim: move it to the last axis, flatten the
                # rest, cumsum along the last axis, then move back.
                perm = [self.cumsum_dim] + [d for d in range(ndim) if d != self.cumsum_dim]
                moved = x.permute(perm).contiguous()
                L = moved.shape[0]
                rest = moved.reshape(L, -1)
                M, N = rest.shape
                yf = torch.empty_like(rest)
                BLOCK_M = 16
                BLOCK_N = 32
                grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
                _cumsum_dim0_kernel[grid](rest, yf, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
                ym = yf.reshape(moved.shape)
                inv = [0] * ndim
                for i, d in enumerate(perm):
                    inv[d] = i
                y = ym.permute(inv).contiguous()

        return y
