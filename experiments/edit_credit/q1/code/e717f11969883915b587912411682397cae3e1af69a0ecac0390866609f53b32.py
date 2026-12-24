import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_kernel(x_ptr, out_ptr,
                            M, S, B, C,
                            BLK_M: tl.constexpr,
                            BLK_S: tl.constexpr,
                            BLK_B: tl.constexpr,
                            BLK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_c = tl.program_id(3)

    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    offs_s = pid_s * BLK_S + tl.arange(0, BLK_S)
    offs_b = pid_b * BLK_B + tl.arange(0, BLK_B)
    offs_c = pid_c * BLK_C + tl.arange(0, BLK_C)

    mask = (offs_m[:, None, None, None] < M) & \
           (offs_s[None, :, None, None] < S) & \
           (offs_b[None, None, :, None] < B) & \
           (offs_c[None, None, None, :] < C)

    # input layout [S, B, C]
    in_off = (offs_s[None, :, None, None] * B + offs_b[None, None, :, None]) * C \
        + offs_c[None, None, None, :]
    x = tl.load(x_ptr + in_off, mask=mask, other=0.0)

    # Hardswish: x * clamp(x + 3, 0, 6) / 6
    hs = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0

    # output layout [M, S, B, C]; first S blocks are hs, next S blocks are x
    o_off = (offs_m[:, None, None, None] * S + offs_s[None, :, None, None]) * B \
        + offs_b[None, None, :, None]
    o_off = o_off * C + offs_c[None, None, None, :]

    in_half = offs_m[:, None, None, None] < S
    val = tl.where(in_half, hs, x)
    tl.store(out_ptr + o_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            S, B, C = x.shape
        else:
            S, B, C = x.shape[0], x.shape[1], x.numel() // (x.shape[0] * x.shape[1])
        M = self.input_dim * S
        out = torch.empty((M, S, B, C), device=x.device, dtype=x.dtype)

        BLK_M = 8
        BLK_S = 16
        BLK_B = 16
        BLK_C = 16

        grid = (triton.cdiv(M, BLK_M), triton.cdiv(S, BLK_S),
                triton.cdiv(B, BLK_B), triton.cdiv(C, BLK_C))
        _stack_hardswish_kernel[grid](x, out, M, S, B, C,
                                      BLK_M=BLK_M, BLK_S=BLK_S,
                                      BLK_B=BLK_B, BLK_C=BLK_C)
        return out
