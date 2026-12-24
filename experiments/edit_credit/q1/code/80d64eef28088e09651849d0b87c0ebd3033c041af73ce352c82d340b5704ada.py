import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                        C, H, W, num_features, pool_h, pool_w,
                        BLK_W: tl.constexpr = 32):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_ohw = tl.program_id(2)
    pid_oh = pid_ohw // pool_w
    pid_ow = pid_ohw % pool_w

    # AdaptiveAvgPool2d mapping on (num_features, W) -> (pool_h, pool_w)
    in_h_start = (pid_oh * num_features) // pool_h
    in_h_end = ((pid_oh + 1) * num_features) // pool_h
    in_w_start = (pid_ow * W) // pool_w
    in_w_end = ((pid_ow + 1) * W) // pool_w

    total = tl.zeros((), dtype=tl.float32)
    for n in range(in_h_start, in_h_end):
        w_offsets = tl.arange(0, BLK_W)
        w_mask = w_offsets < W
        # indices[b, c, n, w] at idx_ptr + ((b*C + c)*num_features + n)*W + w
        idx = tl.load(idx_ptr + ((pid_b * C + pid_c) * num_features + n) * W + w_offsets,
                      mask=w_mask, other=0)
        # x[b, c, idx, w] at x_ptr + ((b*C + c)*H + idx)*W + w
        x_vals = tl.load(x_ptr + ((pid_b * C + pid_c) * H + idx) * W + w_offsets,
                         mask=w_mask, other=0.0)
        w_pool_mask = (w_offsets >= in_w_start) & (w_offsets < in_w_end)
        total += tl.sum(tl.where(w_pool_mask, x_vals, 0.0))

    count = (in_h_end - in_h_start) * (in_w_end - in_w_start)
    result = total / count

    # out[b, c, oh, ow] at out_ptr + ((b*C + c)*pool_h + oh)*pool_w + ow
    tl.store(out_ptr + ((pid_b * C + pid_c) * pool_h + pid_oh) * pool_w + pid_ow,
             result)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        num_features = indices.shape[2]
        pool_h, pool_w = self.pool_output_size
        out = torch.empty((B, C, pool_h, pool_w), device=x.device, dtype=x.dtype)

        grid = (B, C, pool_h * pool_w)
        _gather_pool_kernel[grid](
            x, indices, out,
            C, H, W, num_features, pool_h, pool_w,
            BLK_W=32,
        )
        return out
