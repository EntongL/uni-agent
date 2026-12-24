import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_normalize_kernel(
    x_ptr, out_ptr,
    M, N,
    p,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)
    ax = tl.abs(x)

    if p == 1:
        s = tl.sum(ax, axis=1)
    else:
        p2 = p * 1.0
        # |x|^p = exp(p * log(|x|)); guard log(0)
        axg = tl.where(ax > 0.0, ax, 1.0)
        ap = tl.exp(p2 * tl.log(axg))
        s = tl.sum(ap, axis=1)
        s = tl.exp(tl.log(s) / p2)

    s = tl.where(s == 0.0, 1.0, s)
    y = ax / s[:, None]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, norm_p, norm_dim):
        super().__init__()
        self.input_size = input_size
        self.norm_p = norm_p
        self.norm_dim = norm_dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        p = self.norm_p
        dim = self.norm_dim
        if dim < 0:
            dim = dim + ndim

        if ndim == 2 and dim == 1:
            M, N = x.shape
            out = torch.empty_like(x)
            BLOCK_M = 32
            BLOCK_N = 128
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _abs_normalize_kernel[grid](x, out, M, N, p, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return out

        # General fallback: reduce over dim, normalize, then move dim back.
        xp = x.permute(dim, *range(ndim))
        xp = xp.reshape(xp.shape[0], -1)
        M, N = xp.shape
        outp = torch.empty_like(xp)
        BLOCK_M = 32
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _abs_normalize_kernel[grid](xp, outp, M, N, p, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        new_shape = list(x.shape[:dim]) + [x.shape[dim]] + list(x.shape[dim + 1:])
        outp = outp.reshape(new_shape)
        outp = outp.permute(*range(ndim))
        return outp
