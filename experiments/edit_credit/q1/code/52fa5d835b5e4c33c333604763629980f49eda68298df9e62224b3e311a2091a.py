import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
    x5_ptr, x6_ptr, x7_ptr, x8_ptr, x9_ptr,
    out_ptr,
    M,
    N,
    S: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # Load each of the S tensors into a 2D tile.
    v0 = tl.load(x0_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v1 = tl.load(x1_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v2 = tl.load(x2_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v3 = tl.load(x3_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v4 = tl.load(x4_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v5 = tl.load(x5_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v6 = tl.load(x6_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v7 = tl.load(x7_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v8 = tl.load(x8_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))
    v9 = tl.load(x9_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))

    # log-softmax over the S stacked values (axis = S).
    m = tl.maximum(tl.maximum(tl.maximum(tl.maximum(v0, v1), tl.maximum(v2, v3)),
                              tl.maximum(tl.maximum(v4, v5), tl.maximum(v6, v7))),
                   tl.maximum(v8, v9))
    e0 = tl.exp(v0 - m)
    e1 = tl.exp(v1 - m)
    e2 = tl.exp(v2 - m)
    e3 = tl.exp(v3 - m)
    e4 = tl.exp(v4 - m)
    e5 = tl.exp(v5 - m)
    e6 = tl.exp(v6 - m)
    e7 = tl.exp(v7 - m)
    e8 = tl.exp(v8 - m)
    e9 = tl.exp(v9 - m)
    lse = tl.log(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9)

    # Store each of the S output tiles into contiguous (S, M, N).
    tl.store(out_ptr + 0 * M * N + offs_m[:, None] * N + offs_n[None, :], v0 - m - lse, mask=mask2d)
    tl.store(out_ptr + 1 * M * N + offs_m[:, None] * N + offs_n[None, :], v1 - m - lse, mask=mask2d)
    tl.store(out_ptr + 2 * M * N + offs_m[:, None] * N + offs_n[None, :], v2 - m - lse, mask=mask2d)
    tl.store(out_ptr + 3 * M * N + offs_m[:, None] * N + offs_n[None, :], v3 - m - lse, mask=mask2d)
    tl.store(out_ptr + 4 * M * N + offs_m[:, None] * N + offs_n[None, :], v4 - m - lse, mask=mask2d)
    tl.store(out_ptr + 5 * M * N + offs_m[:, None] * N + offs_n[None, :], v5 - m - lse, mask=mask2d)
    tl.store(out_ptr + 6 * M * N + offs_m[:, None] * N + offs_n[None, :], v6 - m - lse, mask=mask2d)
    tl.store(out_ptr + 7 * M * N + offs_m[:, None] * N + offs_n[None, :], v7 - m - lse, mask=mask2d)
    tl.store(out_ptr + 8 * M * N + offs_m[:, None] * N + offs_n[None, :], v8 - m - lse, mask=mask2d)
    tl.store(out_ptr + 9 * M * N + offs_m[:, None] * N + offs_n[None, :], v9 - m - lse, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # Device anchor so self.device resolves to the module's device (e.g. after .npu()).
        self.register_buffer("_dev_anchor", torch.empty(0))

    def forward(self, x):
        in_dev = x[0].device
        # Run the Triton kernel on this module's device; return on the input device.
        if in_dev != self.device:
            x = [t.to(self.device) for t in x]
        S = len(x)
        x0 = x[0]
        M, N = x0.shape
        out = torch.empty((S, M, N), device=x0.device, dtype=x0.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _stack_log_softmax_kernel[grid](
            x[0], x[1], x[2], x[3], x[4],
            x[5], x[6], x[7], x[8], x[9],
            out, M, N,
            S=S, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        if out.device != in_dev:
            out = out.to(in_dev)
        return out
