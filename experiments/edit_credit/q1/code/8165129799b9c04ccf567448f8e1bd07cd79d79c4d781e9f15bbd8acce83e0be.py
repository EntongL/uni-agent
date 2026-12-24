import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     S, C, H, D,
                     s0, s1,
                     BLOCK_D: tl.constexpr):
    # program -> one (s, c, h) element, reduce over contiguous D
    idx = tl.program_id(0)
    h = idx % H
    t = idx // H
    c = t % C
    k = t // C
    s = s0 + k

    base = X + ((s * C + c) * H + h) * D
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    acc = float('-inf')
    for d0 in tl.range(0, D, BLOCK_D):
        x = tl.load(base + d0 + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(x))

    res = tl.log2(acc)
    out_ptrs = OUT + (s * H + h) * D + offs
    tl.store(out_ptrs, res, mask=mask)


def _launch(x, out):
    S, C, H, D = x.shape
    BLOCK_D = 256
    per_s = C * H
    n = S * per_s
    s0 = 0
    while s0 < S:
        s1 = min(S, s0 + 65535 // per_s)
        _max_log2_kernel[((s1 - s0) * per_s,)](x, out, S, C, H, D,
                                               s0, s1, BLOCK_D=BLOCK_D)
        s0 = s1


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        S, C, H, D = x.shape
        out = torch.empty((S, 1, H, D), dtype=x.dtype, device=x.device)
        _launch(x, out)
        return out
