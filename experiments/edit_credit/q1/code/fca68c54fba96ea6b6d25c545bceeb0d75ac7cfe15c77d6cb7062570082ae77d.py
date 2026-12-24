import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_zeros_kernel(x_ptr, out_ptr,
                         B, C, H, W,
                         BLOCK_SIZE: tl.constexpr):
    # Reference: F.cosine_similarity(abs(x), zeros_like(x), dim=1) on (B,C,H,W).
    # Reduces over dim 1 (C) -> output shape (B, H, W).
    # b = zeros_like(x) -> 0, so cosine_similarity == 0 for every element.
    total = B * H * W
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for idx in range(pid, total, nprog):
        b = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < C

        # x[b, c, h, w] = x_ptr + b*C*H*W + c*H*W + h*W + w
        a = tl.load(x_ptr + b * C * H * W + offs * H * W + h * W + w,
                    mask=mask, other=0.0)
        a = tl.abs(a)
        bvec = tl.zeros([BLOCK_SIZE], dtype=a.dtype)

        dot_ab = tl.sum(a * bvec)
        norm_a = tl.sqrt(tl.sum(a * a))
        norm_b = tl.sqrt(tl.sum(bvec * bvec))
        denom = norm_a * norm_b

        val = tl.where(denom == 0, 0.0, dot_ab / denom)

        # out[b, h, w] = out_ptr + b*H*W + h*W + w
        tl.store(out_ptr + b * H * W + h * W + w, val)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(C)
        grid = (256,)
        _cosine_zeros_kernel[grid](x, out, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
