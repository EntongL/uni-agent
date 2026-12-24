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
    # Each program handles a 2D tile of the output (M x N), which is square-ish.
    # result[i, j] = (relu(x[i, j]) != 0) OR (relu(x[j, i]) != 0)
    #              = (x[i, j] > 0) OR (x[j, i] > 0)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # x[i, j]: row-major, offset i * N + j
    x_main_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_main = tl.load(x_main_ptrs, mask=mask2d, other=0.0)

    # x[j, i]: offset j * N + i  =>  offs_n[:, None] * N + offs_m[None, :]
    x_trans_ptrs = x_ptr + offs_n[:, None] * N + offs_m[None, :]
    x_trans = tl.load(x_trans_ptrs, mask=mask2d, other=0.0)

    a = x_main > 0.0
    b = x_trans > 0.0
    res = a | b

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _relu_logical_or_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
