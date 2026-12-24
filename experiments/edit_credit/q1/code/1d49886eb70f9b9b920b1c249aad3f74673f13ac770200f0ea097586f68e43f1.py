import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    Xp, Op,
    B, C, H, W,
    K, KH, KW,
    shift,
    BLOCK: tl.constexpr,
):
    n = tl.arange(0, BLOCK)
    mask = n < W

    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)

    total = B * C * K * H * W
    for idx in tl.range(pid, total, num_prog):
        b = idx // (C * K * H * W)
        rem = idx % (C * K * H * W)
        c = rem // (K * H * W)
        rem = rem % (K * H * W)
        k = rem // (H * W)
        p = rem % (H * W)
        y = p // W  # output patch row

        # roll by shift on H and W: src_h = (y + kh + shift) % H, src_w = (n + kw + shift) % W
        src_row = ((y + k * KH + shift) % H) * W
        src_col = (n + k * KW + shift) % W
        src_idx = src_row + src_col

        xoff = ((b * C + c) * H * W + src_idx).to(tl.int64)
        v = tl.load(Xp + xoff, mask=mask)

        # output index: row = ((b*C + c)*K + k) * (H*W) + p, then + n
        ooff = ((((b * C + c) * K + k) * H * W + p) * W + n).to(tl.int64)
        tl.store(Op + ooff, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.kernel_size
        K = KH * KW
        shift = self.shift_amount % H if H > 0 else 0

        out = torch.empty((B, C * K, H * W), dtype=x.dtype, device=x.device)

        BLOCK = max(triton.next_power_of_2(W), 1)
        grid = (256,)
        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            K, KH, KW,
            shift,
            BLOCK=BLOCK,
        )
        return out
