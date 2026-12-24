import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _selfattn_kernel(
    x_ptr,
    out_ptr,
    M,
    scale,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # gather this program's row block x[m, :]
    x = tl.load(x_ptr + offs_m[:, None] * M, mask=mask_m[:, None], other=0.0)

    # per-column sums of x[m, c] over the block
    s1 = tl.sum(x, 0)            # [BLOCK_M]
    s2 = tl.sum(x * x, 0)        # [BLOCK_M]

    # per-row attention scores: scale * x[j, m] for each row j
    s = x * scale                # [BLOCK_M, BLOCK_M]
    e = tl.exp(s)
    se = tl.sum(e, 1)            # [BLOCK_M] sum_j exp(s[j, m])

    # out[m, c] = (s2[c]*s1[m] - s2[m]*s1[c]) / (se[m]*s1[c])
    denom = se[:, None] * s1[None, :]
    num = s2[None, :] * s1[:, None] - s2[:, None] * s1[None, :]
    out = num / denom

    tl.store(out_ptr + offs_m[:, None] * M + tl.arange(0, BLOCK_M)[None, :],
             out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[-1]
        out = torch.empty_like(x)
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _selfattn_kernel[grid](x, out, M, self.scaling_factor, BLOCK_M)
        return out
