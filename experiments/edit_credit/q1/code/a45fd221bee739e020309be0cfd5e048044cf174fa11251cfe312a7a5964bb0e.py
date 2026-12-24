import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    # Mirror reference exactly:
    #   A = relu(x)                       -> A[i,j] = max(x[i,j], 0)
    #   result[i,j] = logical_or(A[i,j], A[j,i])
    # torch.logical_or on floats is a nonzero test (a != 0), which is True for NaN.
    # We replicate that with (relu_val != 0.0) so NaN/edge semantics match eager.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # A[i, j] = relu(x[i, j])
    x_main = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    a = tl.maximum(x_main, 0.0)

    # A[j, i] = relu(x[j, i])
    x_trans = tl.load(x_ptr + offs_n[:, None] * N + offs_m[None, :], mask=mask2d, other=0.0)
    b = tl.maximum(x_trans, 0.0)

    # logical_or via nonzero test, matching torch semantics (NaN -> True)
    res = (a != 0.0) | (b != 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        xc = x.contiguous()
        M = xc.shape[0]
        N = xc.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=xc.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _relu_logical_or_kernel[grid](xc, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
