import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_isinf_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask)
    # isinf via bit manipulation on float32
    # Clear sign bit to get magnitude bits, then check if == 0x7F800000 (inf pattern)
    x_int = x.to(tl.int32, bitcast=True)
    mag_bits = x_int & 0x7FFFFFFF
    INF_BITS = 0x7F800000
    result = (mag_bits == INF_BITS)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_squeezed = torch.squeeze(x)
        M, N = x_squeezed.shape[0], x_squeezed.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _squeeze_isinf_kernel[grid](x_squeezed, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
