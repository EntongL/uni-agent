import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(X, OUT,
                             C, H, W, HW,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = (pid_b * C + pid_c) * HW

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    h_mask = offs_h < H
    w_mask = offs_w < W
    mask = h_mask[:, None] & w_mask[None, :]

    for start in range(0, HW, BLOCK_H * BLOCK_W):
        offs = start + offs_h[:, None] * W + offs_w[None, :]
        x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        # PyTorch hard_sigmoid: clamp(0, (x + 3)/6, 1)
        s = (x + 3.0) / 6.0
        s = tl.maximum(s, 0.0)
        s = tl.minimum(s, 1.0)
        acc += s

    denom = H * W
    m = tl.sum(acc) / denom
    tl.store(OUT + pid_b * C + pid_c, m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x32 = x.contiguous().float()
        out = torch.empty((B, C), dtype=x32.dtype, device=x32.device)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B, C)
        _hardsigmoid_mean_kernel[grid](x32, out, C, H, W, HW,
                                       BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    import torch.nn.functional as F

    bs, ch, h, w = 128, 64, 32, 32
    x = torch.randn(bs, ch, h, w)

    ref = Model_ref = None
    import sys
    sys.path.insert(0, "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level2_hardsigmoid_mean-f508188ee31d4fa09ffd41b9bf02dfc6")
    from reference import Model as RefModel

    r = RefModel()(x)
    n = ModelNew()(x)
    print("max abs err:", (r - n).abs().max().item())
    print("shape ref", r.shape, "new", n.shape)
