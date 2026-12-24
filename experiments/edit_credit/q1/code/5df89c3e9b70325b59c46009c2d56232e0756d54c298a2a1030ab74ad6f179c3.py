import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    src_row = offs_m // 2
    x_idx = src_row[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)

    out_idx = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + out_idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)

        if not hasattr(self, "_dbg"):
            self._dbg = True
            print("[DBG] x.shape", tuple(x.shape), "x.dtype", x.dtype,
                  "x.stride", tuple(x.stride()), "x.is_contig", x.is_contiguous())
            print("[DBG] out.shape", tuple(out.shape), "out.dtype", out.dtype,
                  "out.stride", tuple(out.stride()), "out.numel", out.numel(),
                  "out.is_contig", out.is_contiguous())

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M * 2, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_repeat_interleave_kernel[grid](x, out, M * 2, N, BLOCK_SIZE=BLOCK_M)
        return out
