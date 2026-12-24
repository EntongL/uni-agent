import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, B, S, S_out,
                           BLOCK_S: tl.constexpr):
    # x : 2D [B, S] contiguous, row-major (x[b, s] at x_ptr + b*S + s)
    # out: 2D [B, S_out] contiguous
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S_out

    base = x_ptr + pid_b * S
    idx0 = 2 * offs_s + 0
    idx1 = 2 * offs_s + 1
    m0 = (idx0 < S) & mask_s
    m1 = (idx1 < S) & mask_s

    x0 = tl.load(base + idx0, mask=m0, other=0.0)
    x1 = tl.load(base + idx1, mask=m1, other=0.0)

    # mish(x) = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    m0m = x0 * tl.math.tanh(tl.log(1.0 + tl.exp(x0)))
    m1m = x1 * tl.math.tanh(tl.log(1.0 + tl.exp(x1)))

    avg = (m0m + m1m) * 0.5

    tl.store(out_ptr + pid_b * S_out + offs_s, avg, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # reference semantics: mish then avg_pool1d(kernel=2, stride=2)
        # 2D [B, S] -> avg_pool1d treats it as [1, B, S] and squeezes -> [B, S//2]
        # pooling over the last (S) dim.
        x2 = x.contiguous()
        B, S = x2.shape
        S_out = (S - 2) // 2 + 1

        out = torch.empty((B, S_out), device=x2.device, dtype=x2.dtype)

        BLOCK_S = 256
        grid = (B, triton.cdiv(S_out, BLOCK_S))

        _mish_avgpool1d_kernel[grid](x2, out, B, S, S_out, BLOCK_S=BLOCK_S)
        return out
