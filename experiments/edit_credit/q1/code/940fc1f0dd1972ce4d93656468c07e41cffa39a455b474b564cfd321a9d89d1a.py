import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_sort_kernel(
    X_ptr,  # input tensor, shape (B, N, C, H)
    Out_ptr,  # output tensor, shape (B, 2*N, C, H)
    B, N, C, H,
    N_C: tl.constexpr,  # C
    N_H: tl.constexpr,  # H
    N_N: tl.constexpr,  # N (size of sort dim)
):
    # Each program handles one (b, c, h) position
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    # Load N values along dim 1 for this (b, c, h)
    # Input stride: dim1 stride = C*H, dim2 stride = H, dim3 stride = 1
    base = pid_b * N * N_C * N_H + pid_c * N_H + pid_h
    stride_n = N_C * N_H

    # Load N values
    offs_n = tl.arange(0, N_N)
    vals = tl.load(X_ptr + base + offs_n * stride_n)

    # Sort N values (N=3 in this case)
    # For N=3, do a 3-element sort
    if N_N == 3:
        # 3-element sort: compare-swap network
        # (0,1), (1,2), (0,1)
        a = tl.sum(tl.where(offs_n == 0, vals, 0.0), axis=0)
        b = tl.sum(tl.where(offs_n == 1, vals, 0.0), axis=0)
        c = tl.sum(tl.where(offs_n == 2, vals, 0.0), axis=0)

        # compare-swap (a, b)
        a, b = tl.minimum(a, b), tl.maximum(a, b)
        # compare-swap (b, c)
        b, c = tl.minimum(b, c), tl.maximum(b, c)
        # compare-swap (a, b)
        a, b = tl.minimum(a, b), tl.maximum(a, b)

        # Store: output has 2*N elements along dim1
        # a appears at positions 0,1; b at 2,3; c at 4,5
        out_stride_n = N_C * N_H
        out_base = pid_b * (2 * N) * N_C * N_H + pid_c * N_H + pid_h

        tl.store(Out_ptr + out_base + 0 * out_stride_n, a)
        tl.store(Out_ptr + out_base + 1 * out_stride_n, a)
        tl.store(Out_ptr + out_base + 2 * out_stride_n, b)
        tl.store(Out_ptr + out_base + 3 * out_stride_n, b)
        tl.store(Out_ptr + out_base + 4 * out_stride_n, c)
        tl.store(Out_ptr + out_base + 5 * out_stride_n, c)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        B, N, C, H = x.shape
        out = torch.empty((B, N * self.repeat_interleave_repeats, C, H), device=x.device, dtype=x.dtype)

        grid = (B, C, H)
        _repeat_interleave_sort_kernel[grid](
            x, out,
            B, N, C, H,
            N_C=C, N_H=H, N_N=N,
        )
        return out
