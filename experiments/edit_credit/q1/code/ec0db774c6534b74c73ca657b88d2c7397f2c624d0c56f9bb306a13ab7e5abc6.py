import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish(
    x_ptr,
    out_ptr,
    M,              # number of (b, h, w) positions
    C,              # num_channels
    K: tl.constexpr,  # topk_k
    x_stride_m,     # input stride per m position (= C*C)
    x_stride_c,     # input stride per channel (= C)
    out_stride_m,   # output stride per m position (= K*C)
    out_stride_k,   # output stride per k (= C)
    BLOCK_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)

    m_mask = offs_m < M
    c_mask = offs_c < C

    x_ptrs = x_ptr + offs_m[:, None] * x_stride_m + offs_c[None, :] * x_stride_c
    x = tl.load(x_ptrs, mask=m_mask[:, None] & c_mask[None, :], other=float('-inf'))

    valid = (c_mask[None, :].to(tl.int1)) & m_mask[:, None]
    for k in tl.static_range(K):
        masked = tl.where(valid, x, float('-inf'))
        mval = tl.max(masked, axis=1)
        midx = tl.argmax(masked, axis=1)
        hs = mval * tl.maximum(tl.minimum(mval + 3.0, 6.0) - 3.0, 3.0) / 6.0
        out_ptrs = out_ptr + offs_m * out_stride_m + k * out_stride_k
        tl.store(out_ptrs, hs, mask=m_mask)
        chosen = (offs_c[None, :] == midx[:, None])
        valid = valid & (~chosen)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.topk_k
        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)
        M = B * H * W
        x_stride_m = C * C
        x_stride_c = C
        out_stride_m = K * C
        out_stride_k = C

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_M = 4
        grid = (triton.cdiv(M, BLOCK_M),)
        _topk_gather_hardswish[grid](
            x, out, M, C, K,
            x_stride_m, x_stride_c,
            out_stride_m, out_stride_k,
            BLOCK_C=BLOCK_C, BLOCK_M=BLOCK_M,
        )
        return out
