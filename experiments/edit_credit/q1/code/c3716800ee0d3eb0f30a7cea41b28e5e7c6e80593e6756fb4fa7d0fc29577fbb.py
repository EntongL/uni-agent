import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel_softmax_reduce(X_ptr, SMAX_ptr, SUMP_ptr,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_2d, other=float('-inf'))

    row_max = tl.max(x_tile, axis=1)
    exp_vals = tl.exp(x_tile - row_max[:, None])
    row_sum = tl.sum(exp_vals, axis=1)
    softmax_tile = exp_vals / row_sum[:, None]

    sm_max = tl.max(softmax_tile, axis=1)
    eq = (softmax_tile == sm_max[:, None]) & mask_2d
    # first-occurrence argmax: min col index where eq is true
    big_idx = tl.where(eq, offs_n[None, :].broadcast_to(BLOCK_M, BLOCK_N), BLOCK_N)
    amax_col = tl.min(big_idx, axis=1)

    # store intermediate results (softmax max and argmax col) for second kernel
    smax_ptrs = SMAX_ptr + offs_m
    tl.store(smax_ptrs, amax_col, mask=offs_m < M)


@triton.jit
def _kernel_onehot_scatter(AMAX_ptr, Out_ptr,
                           M, NC,
                           BLOCK_M: tl.constexpr, BLOCK_NC: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_nc = tl.arange(0, BLOCK_NC)
    mask_m = offs_m < M
    mask_nc = offs_nc < NC
    mask_2d = mask_m[:, None] & mask_nc[None, :]

    amax_vals = tl.load(AMAX_ptr + offs_m, mask=mask_m, other=0)
    # one-hot: out[m, nc] = 1 if nc == amax[m] else 0
    oh = (offs_nc[None, :] == amax_vals[:, None]).to(tl.int64)
    out_ptrs = Out_ptr + offs_m[:, None] * NC + offs_nc[None, :]
    tl.store(out_ptrs, oh, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dim = int(dim)

    def forward(self, x):
        M, N = x.shape
        NC = self.num_classes
        dev = x.device

        BM = 16
        BN = triton.next_power_of_2(N)
        BNC = triton.next_power_of_2(NC)

        amax_buf = torch.empty((M,), dtype=torch.int32, device=dev)
        out = torch.empty((M, NC), dtype=torch.int64, device=dev)

        BM_actual = triton.next_power_of_2(M)
        grid1 = (triton.cdiv(M, BM_actual),)
        _kernel_softmax_reduce[grid1](
            x, amax_buf, amax_buf,
            M, N,
            BLOCK_M=BM_actual, BLOCK_N=BN,
            num_warps=1,
        )

        BM2 = triton.next_power_of_2(M)
        grid2 = (triton.cdiv(M, BM2),)
        _kernel_onehot_scatter[grid2](
            amax_buf, out,
            M, NC,
            BLOCK_M=BM2, BLOCK_NC=BNC,
            num_warps=1,
        )
        return out
