import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    N,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for i in range(pid, N, nprog):
        # each iteration handles one (b, c, oh, ow) output element
        ow = i % (W // 2)
        tmp = i // (W // 2)
        oh = tmp % (H // 2)
        tmp2 = tmp // (H // 2)
        oc = tmp2 % C
        b = tmp2 // C

        base = (b * C + oc) * H * W

        # 2D tile covering the 2x2 window: rows {2*oh, 2*oh+1}, cols {2*ow, 2*ow+1}
        offs_r = tl.arange(0, BLOCK_H)
        offs_c = tl.arange(0, BLOCK_W)
        in_idx = base + (2 * oh + offs_r[:, None]) * W + (2 * ow + offs_c[None, :])
        x = tl.load(x_ptr + in_idx)

        # hardtanh clamp to [-1, 1]
        x = tl.minimum(tl.maximum(x, -1.0), 1.0)

        # max over the whole 2x2 window
        m = tl.max(x, axis=None)

        out_base = (b * C + oc) * (H // 2) * (W // 2) + oh * (W // 2) + ow
        tl.store(out_ptr + out_base, m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, H // 2, W // 2), device=x.device, dtype=x.dtype)

        N = B * C * (H // 2) * (W // 2)
        grid = (256,)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, C, H, W, N,
            BLOCK_H=2,
            BLOCK_W=2,
        )
        return out
