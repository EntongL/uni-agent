import torch
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(
    x_ptr, out_ptr,
    num_channels: tl.constexpr, topk_k: tl.constexpr,
    H: tl.constexpr, W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    w = pid % W
    h = (pid // W) % H
    batch = pid // (H * W)

    ch_offsets = tl.arange(0, BLOCK)
    x_vals = tl.load(x_ptr + (batch * num_channels + ch_offsets) * H * W + h * W + w)

    mask = tl.ones([BLOCK], dtype=tl.int1)
    for k_idx in tl.static_range(topk_k):
        masked_vals = tl.where(mask, x_vals, -float('inf'))
        max_val = tl.max(masked_vals)
        result = max_val * tl.minimum(tl.maximum(max_val + 3, 0), 6) / 6
        tl.store(out_ptr + (batch * topk_k + k_idx) * H * W + h * W + w, result)
        is_max = (masked_vals == max_val) & mask
        cumsum = tl.cumsum(is_max.to(tl.int32))
        remove = is_max & (cumsum == 1)
        mask = mask & (~remove)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        out = torch.empty((x.shape[0], self.topk_k, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        H, W = x.shape[2], x.shape[3]
        grid = (x.shape[0] * H * W,)
        _topk_hardswish_kernel[grid](x, out, self.num_channels, self.topk_k, H, W, BLOCK=64)
        return out
