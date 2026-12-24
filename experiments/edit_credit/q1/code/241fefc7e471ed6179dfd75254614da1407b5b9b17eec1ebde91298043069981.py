import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_flat_kernel(
    x_ptr, out_ptr,
    M, N, total,
    BLOCK_SIZE: tl.constexpr,
):
    # Flat 1D elementwise over the (M, N) output. For flat index e:
    #   i = e // N ; j = e % N
    #   result[e] = (relu(x[i, j]) != 0) OR (relu(x[j, i]) != 0)
    # torch.logical_or on floats is a nonzero test; NaN -> True, matched by (relu_val != 0).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    i = offs // N          # row of x[i, j]
    j = offs % N           # col of x[i, j]

    # x[i, j] at flat offset i * N + j == offs
    v_main = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # x[j, i] at flat offset j * N + i
    trans_off = j * N + i
    v_trans = tl.load(x_ptr + trans_off, mask=mask, other=0.0)

    a = tl.maximum(v_main, 0.0)
    b = tl.maximum(v_trans, 0.0)

    res = (a != 0.0) | (b != 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        xc = x.contiguous()
        M = xc.shape[0]
        N = xc.shape[1]
        total = M * N
        out = torch.empty((M, N), dtype=torch.bool, device=xc.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_logical_or_flat_kernel[grid](xc, out, M, N, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
