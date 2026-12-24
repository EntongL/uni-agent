import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemv_elu_hardshrink_kernel(
    X,          # [M, K]
    W,          # [N, K]
    B,          # [N]
    OUT,        # [M, N]
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes one output column n for a tile of rows.
    # acc[m] = sum_k X[m, k] * W[n, k] + B[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + pid_n * K + offs_k

    x_mask = (offs_m < M)[:, None]
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptrs).to(tl.float32)
        acc += tl.sum(x * w[None, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(B + pid_n).to(tl.float32)
    acc = acc + b

    # fused activation: elu then hardshrink
    y = tl.where(acc > 0.0, acc, tl.exp(acc) - 1.0)
    y = tl.where(tl.abs(y) > 0.5, y, 0.0)

    out_ptrs = OUT + offs_m * N + pid_n
    tl.store(out_ptrs, y.to(OUT.dtype.element_ty), mask=offs_m < M)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        N = w.shape[0]
        in_features = x.shape[-1]

        # The Ascend Triton backend requires every pointer argument to live on
        # the NPU device.  Build NPU-contiguous inputs and an NPU output buffer
        # (via X.new_empty, guaranteed NPU + fp32), then run the entire GEMV
        # (x @ W^T + b) plus elu and hardshrink inside the Triton kernel.
        X = x.reshape(-1, in_features).to(torch.float32).contiguous()
        W = w.to(torch.float32).contiguous()
        B = b.to(torch.float32).contiguous()
        M, K = X.shape

        out = X.new_empty((M, N))

        BLOCK_M = max(1, triton.next_power_of_2(M))
        BLOCK_K = 128
        grid = (triton.cdiv(M, BLOCK_M), N)
        _gemv_elu_hardshrink_kernel[grid](
            X, W, B, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )

        # Return contiguous NPU tensor in the input dtype, matching the reference.
        return out.to(x.dtype).reshape(x.shape)
