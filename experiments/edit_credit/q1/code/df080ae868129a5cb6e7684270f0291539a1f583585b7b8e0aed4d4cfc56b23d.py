import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     N, H, S, C,
                     BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_S: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)

    off_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    off_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    off_c = tl.arange(0, BLOCK_C)

    mask = (off_h[:, None, None] < H) & (off_s[None, :, None] < S) & (off_c[None, None, :] < C)

    base = X + pid_n * H * S * C + off_h[:, None, None] * S * C + off_s[None, :, None] * C + off_c[None, None, :]
    vals = tl.load(base, mask=mask, other=float('-inf'))

    m = tl.max(vals, axis=2)  # [BH, BS]

    obase = Out + pid_n * H * S + off_h[:, None] * S + off_s[None, :]
    tl.store(obase, tl.log2(m), mask=(off_h[:, None] < H) & (off_s[None, :] < S))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, S = x.shape
        out = torch.empty((N, 1, H, S), dtype=x.dtype, device=x.device)

        BLOCK_N = 1
        BLOCK_H = 32
        BLOCK_S = 32
        BLOCK_C = triton.next_power_of_2(C)

        grid = (N, triton.cdiv(H, BLOCK_H), triton.cdiv(S, BLOCK_S))
        _max_log2_kernel[grid](x, out, N, H, S, C,
                               BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C)
        return out
