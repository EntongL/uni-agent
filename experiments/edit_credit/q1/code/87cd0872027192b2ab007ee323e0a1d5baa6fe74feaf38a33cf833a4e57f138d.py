import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    Xp, Outp,
    C, R, K,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C

    base = Xp + row * C
    x = tl.load(base + cols, mask=mask, other=float("-inf"))

    # log_softmax over C
    mx = tl.max(x, 0)
    # shift to avoid overflow
    xe = tl.where(mask, x - mx, float("-inf"))
    ex = tl.exp(xe)
    s = tl.sum(tl.where(mask, ex, 0.0), 0)
    lse = mx + tl.log(s)
    ls = tl.where(mask, x - lse, float("-inf"))

    # topk: repeated argmax, mask selected
    out_base = Outp + row * K
    NEG = float("-inf")
    cur = ls
    for i in tl.static_range(K):
        mval = tl.max(cur, 0)
        mcol = tl.argmax(cur, 0)
        tl.store(out_base + i, mval)
        # mask out the selected column
        cur = tl.where(cols == mcol, NEG, cur)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.k
        # permute to (B, H, W, C) then view (R, C)
        # We need contiguous (R, C) layout with C contiguous.
        # x.permute(0,2,3,1) gives (B,H,W,C); .contiguous().reshape(R, C)
        xt = x.permute(0, 2, 3, 1).contiguous()
        R = B * H * W
        x2d = xt.view(R, C)

        out2d = torch.empty((R, K), device=x.device, dtype=x2d.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_topk_kernel[(R,)](
            x2d, out2d, C, R, K, BLOCK_C=BLOCK_C,
        )

        # out2d (R, K) -> (B, H, W, K) -> (B, K, H, W)
        out = out2d.view(B, H, W, K).permute(0, 3, 1, 2).contiguous()
        return out


def get_inputs():
    batch_size = 16
    num_classes = 10
    height, width = (1, 1)
    x = torch.randn(batch_size, num_classes, height, width)
    return [x]


def get_init_inputs():
    k = 5
    return [k]
