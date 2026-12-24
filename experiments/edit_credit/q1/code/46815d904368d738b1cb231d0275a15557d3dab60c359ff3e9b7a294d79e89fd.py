import torch
import torch.nn as nn
import triton
import triton.language as tl


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _attn_fwd_kernel(
    x_ptr, o_ptr,
    M, H,
    scaling_factor,
    BM: tl.constexpr,
    BH: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_h = pid_h * BH + tl.arange(0, BH)

    mask_m = offs_m < M
    mask_h = offs_h < H

    # x shape [M, H]; Q == K == V == x (self attention, single head)
    q_ptrs = x_ptr + offs_m[:, None] * H + offs_h[None, :]
    q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_h[None, :], other=0.0)

    # k^T: [H, M]
    kT_ptrs = x_ptr + offs_h[:, None] * H + offs_m[None, :]
    kT = tl.load(kT_ptrs, mask=mask_h[:, None] & mask_m[None, :], other=0.0)

    # scores = Q @ K^T : [BM, BM]
    scores = tl.dot(q, kT) * scaling_factor
    scores = tl.where(mask_m[None, :], scores, float('-inf'))

    # row-wise softmax (no causal mask)
    row_max = tl.max(scores, axis=1)
    scores = scores - row_max[:, None]
    exp_scores = tl.exp(scores)
    row_sum = tl.sum(exp_scores, axis=1)
    attn = exp_scores / row_sum[:, None]

    # out = attn @ V : [BM, BH]
    v_ptrs = x_ptr + offs_m[:, None] * H + offs_h[None, :]
    v = tl.load(v_ptrs, mask=mask_m[:, None] & mask_h[None, :], other=0.0)
    out = tl.dot(attn, v)

    o_ptrs = o_ptr + offs_m[:, None] * H + offs_h[None, :]
    tl.store(o_ptrs, out, mask=mask_m[:, None] & mask_h[None, :])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        M, H = x.shape
        o = torch.empty_like(x)

        # full-tile flash attention: BM = next_pow2(M) capped, BH = next_pow2(H) capped
        BM = min(128, max(16, _next_pow2(M)))
        BH = min(128, max(16, _next_pow2(H)))
        # ensure at least 16 for tl.dot min dim
        BM = max(16, BM)
        BH = max(16, BH)

        grid_m = triton.cdiv(M, BM)
        grid_h = triton.cdiv(H, BH)

        _attn_fwd_kernel[(grid_m, grid_h)](
            x, o, M, H, self.scaling_factor,
            BM=BM, BH=BH,
        )
        return o
