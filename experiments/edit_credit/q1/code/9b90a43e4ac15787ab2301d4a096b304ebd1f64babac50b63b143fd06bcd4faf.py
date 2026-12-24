import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_kernel(x_ptr, out_ptr,
                            M, S, B, C,
                            NS, NB, NC,
                            BLK_S: tl.constexpr,
                            BLK_B: tl.constexpr,
                            BLK_C: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    stride = NS * NB * NC

    for idx in range(pid, M * NS * NB * NC, stride):
        # decompose idx -> (m, s, b, c)
        rem = idx % (NS * NB * NC)
        c_tile = rem % NC
        rem = rem // NC
        b_tile = rem % NB
        rem = rem // NB
        s_tile = rem % NS
        m = idx // (NS * NB * NC)

        offs_s = s_tile * BLK_S + tl.arange(0, BLK_S)
        offs_b = b_tile * BLK_B + tl.arange(0, BLK_B)
        offs_c = c_tile * BLK_C + tl.arange(0, BLK_C)

        mask = (offs_s[:, None] < S) & (offs_b[None, :] < B) & (offs_c < C)

        # input layout [S, B, C]
        in_off = (offs_s[:, None] * B + offs_b[None, :]) * C + offs_c[None, :]
        x = tl.load(x_ptr + in_off, mask=mask, other=0.0)

        # Hardswish: x * clamp(x + 3, 0, 6) / 6
        hs = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0

        # output layout [M, S, B, C]; first S blocks are hs, next S blocks are x
        o_off = (m * S + offs_s[:, None]) * B + offs_b[None, :]
        o_off = o_off * C + offs_c[None, :]

        val = tl.where(m < S, hs, x)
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

        BLK_S = 16
        BLK_B = 16
        BLK_C = 16
        NS = triton.cdiv(S, BLK_S)
        NB = triton.cdiv(B, BLK_B)
        NC = triton.cdiv(C, BLK_C)

        grid = (256,)
        _stack_hardswish_kernel[grid](x, out, M, S, B, C, NS, NB, NC,
                                      BLK_S=BLK_S, BLK_B=BLK_B, BLK_C=BLK_C)
        return out
