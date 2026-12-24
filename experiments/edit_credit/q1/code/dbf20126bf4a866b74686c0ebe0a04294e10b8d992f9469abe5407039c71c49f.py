import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_dim0_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    S: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_s = tl.arange(0, BLOCK_S)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_s = offs_s < S
    mask2d = mask_m[:, None] & mask_n[None, :]
    mask3d = mask_s[:, None, None] & mask2d[None, :, :]

    # Load BLOCK_S x BLOCK_M x BLOCK_N from contiguous (S, M, N)
    base = x_ptr + offs_s[:, None, None] * M * N
    ptrs = base + offs_m[None, :, None] * N + offs_n[None, None, :]
    vals = tl.load(ptrs, mask=mask3d, other=float("-inf"))

    # log_softmax along S (axis 0)
    m = tl.max(vals, 0)
    e = tl.exp(vals - m[:, None, :])
    lse = tl.log(tl.sum(e, 0))
    out = vals - m[:, None, :] - lse[:, None, :]

    # Store BLOCK_S x BLOCK_M x BLOCK_N
    obase = out_ptr + offs_s[:, None, None] * M * N
    optrs = obase + offs_m[None, :, None] * N + offs_n[None, None, :]
    tl.store(optrs, out, mask=mask3d)


def _compute_device(x0):
    d = x0.device
    if d.type == "npu" or d.type == "cuda":
        return d
    if torch.npu.is_available():
        return torch.device("npu", torch.npu.current_device())
    return d


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        S = len(x)
        x0 = x[0]
        M, N = x0.shape
        in_dev = x0.device
        dev = _compute_device(x0)
        stacked = torch.stack(x, dim=self.dim).to(dev).contiguous()
        out = torch.empty((S, M, N), device=dev, dtype=stacked.dtype)

        BLOCK_S = triton.next_power_of_2(S)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _log_softmax_dim0_kernel[grid](
            stacked, out, M, N,
            S=S, BLOCK_S=BLOCK_S, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        if out.device != in_dev:
            out = out.to(in_dev)
        return out
