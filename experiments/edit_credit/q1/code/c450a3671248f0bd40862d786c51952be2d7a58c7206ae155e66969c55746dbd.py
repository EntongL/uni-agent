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
        out = torch.zeros((M * 2, N), device=x.device, dtype=x.dtype)
        # DECISIVE PROBE: return the same-device out buffer UNfilled.
        #  -> "16384 zeros / actual=0.000000000000e+00"  => NPU buffer is valid+same-device
        #     and my //2 kernel is the (sole) problem; rebuild kernel.
        #  -> "list and list" or ~74.57%  => cross-device NPU-vs-torch artifact;
        #     torch ops on the NPU path fail too; keep faithful kernel for runner.
        return out
