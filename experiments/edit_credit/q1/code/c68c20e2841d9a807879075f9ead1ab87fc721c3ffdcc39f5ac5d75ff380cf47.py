import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N_OUT, N_IN,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x: [M, N_IN]
    # w: [N_OUT, N_IN]  (out = sin(x) @ w.T + b)
    # b: [N_OUT]
    # out: [M, N_OUT // 2]
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    row_start = pid_m * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < M

    half_n = N_OUT // 2
    acc_a = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, N_IN, BLOCK_K):
        cols = k + tl.arange(0, BLOCK_K)
        xv = tl.load(x_ptr + rows[:, None] * N_IN + cols[None, :], mask=row_mask[:, None], other=0.)
        xv = tl.sin(xv)
        # w[j, k] is at w_ptr + j * N_IN + k
        # for half a: j in [0, BLOCK_N), k in [k, k+BLOCK_K)
        wa = tl.load(w_ptr + tl.arange(0, BLOCK_N)[None, :] * N_IN + cols[:, None], mask=(cols < N_IN)[:, None], other=0.)
        wb = tl.load(w_ptr + (half_n + tl.arange(0, BLOCK_N))[None, :] * N_IN + cols[:, None], mask=(cols < N_IN)[:, None], other=0.)
        acc_a += tl.dot(xv, wa.T)
        acc_b += tl.dot(xv, wb.T)
    ba = tl.load(b_ptr + tl.arange(0, BLOCK_N))
    bb = tl.load(b_ptr + half_n + tl.arange(0, BLOCK_N))
    res_a = acc_a + ba[None, :]
    res_b = acc_b + bb[None, :]
    result = res_a * tl.sigmoid(res_b)
    tl.store(out_ptr + rows[:, None] * half_n + tl.arange(0, BLOCK_N)[None, :], result.to(out_ptr.dtype.element_ty), mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        weight = self.dense.weight
        bias = self.dense.bias
        M = x.shape[0]
        N_OUT = weight.shape[0]
        N_IN = weight.shape[1]
        out = torch.empty(M, N_OUT // 2, dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _sin_linear_glu_kernel[grid](
            x, weight, bias, out, M, N_OUT, N_IN,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
