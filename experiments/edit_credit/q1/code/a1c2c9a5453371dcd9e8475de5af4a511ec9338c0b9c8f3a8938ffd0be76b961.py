import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(
    X, OUT,
    B, D, H, W,
    BLOCK_N: tl.constexpr,
):
    HW = H * W
    DHW = D * HW

    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < B * HW

    # decode n -> (b, h, w)
    b = offs_n // HW
    rem = offs_n % HW
    h = rem // W
    w = rem % W

    # base offset for d=0 in flattened (B,D,H,W) layout
    base = b * DHW + h * W + w

    d = tl.arange(0, D)
    offsets = base[:, None] + d[None, :] * HW
    mask2d = n_mask[:, None]

    vals = tl.load(X + offsets, mask=mask2d, other=float("inf"))

    # r[n, i] = count of j such that vals[n, j] < vals[n, i]
    cmp = vals[:, :, None] < vals[:, None, :]
    r = cmp.to(tl.int32).sum(axis=1)  # [BN, D]

    # y[n, d] = index i such that r[n, i] == d
    eq = (r[:, :, None] == d[None, None, :]).to(tl.int32)  # [BN, i, d]
    y = (eq * d[None, :, None]).sum(axis=1)  # [BN, d]

    tl.store(OUT + offsets, y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)

        # argsort along self.dim then flatten. We generalise by moving the
        # sort dim to axis 1 and flattening, matching the reference behaviour.
        # For the reference shape the sort dim is 1 already.
        # Build a view where the sort dim becomes the inner-of-3 "d" axis and
        # the rest collapse into the (b, h, w) batch of positions.
        #
        # Generic handling: move dim to position 1, then reshape into
        # (B, D, H, W) by folding remaining dims.
        x_m = torch.movedim(x, self.dim, 1).contiguous()
        s = x_m.shape
        B = s[0]
        D = s[1]
        HW = 1
        for i in range(2, len(s)):
            HW *= s[i]
        H = s[2] if len(s) > 2 else 1
        W = s[3] if len(s) > 3 else (s[2] if len(s) > 2 else 1)
        # ensure W = product of dims 3.. ; but kernel only needs H,W for decode
        # where H*W == HW and we treat w in [0,W). Use H = s[2] (or 1), W = HW/H.
        if len(s) > 2:
            H = s[2]
        else:
            H = 1
        W = HW // H

        x2 = x_m.reshape(B, D, H, W)
        out2 = torch.empty_like(x2)

        N = B * HW
        BLOCK_N = 256
        grid = (triton.cdiv(N, BLOCK_N),)
        _argsort_flatten_kernel[grid](
            x2, out2, B, D, H, W, BLOCK_N=BLOCK_N,
        )

        # out2 is argsorted along dim 1 of x_m. Restore original dim ordering,
        # then flatten exactly like the reference.
        out_orig = torch.movedim(out2, 1, self.dim).reshape(shape)
        return self.flatten(out_orig)


def get_inputs():
    batch_size = 16
    num_features = 3
    height = 256
    width = 256
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [1]
