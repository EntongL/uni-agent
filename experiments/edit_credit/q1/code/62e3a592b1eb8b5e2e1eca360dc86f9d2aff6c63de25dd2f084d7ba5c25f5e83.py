import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _csf_kernel(x_ptr, out_ptr, seq_len, BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    mask = offs_s < seq_len

    xs = tl.load(x_ptr + pid_b * seq_len + offs_s, mask=mask, other=float("-inf"))
    xcs = tl.cumsum(xs, axis=0)

    row_max = tl.max(xcs, axis=0)
    e = tl.exp(xcs - row_max)
    denom = tl.sum(e, axis=0)

    tl.store(out_ptr + pid_b * seq_len + offs_s, e / denom, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        if x.dim() != 2:
            return x
        B, S = x.shape
        if S <= 1:
            return x
        BLOCK_S = max(16, triton.next_power_of_2(S))
        out = torch.empty_like(x)
        _csf_kernel[(B,)](x, out, S, BLOCK_S=BLOCK_S)
        return out
