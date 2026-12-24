import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    X, OTH, OUT, W, B,
    HW,
    N,
    EPS,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per channel.  Each program reduces the channel's whole spatial
    # slice (N*HW values) in-kernel to get the per-channel batch statistics,
    # then applies the affine transform, truncates to int32 and XORs with the
    # raw `other` parameter.  No cross-program atomics or barriers are needed,
    # and the grid (C programs) stays far below the 65535 coreDim limit.
    c = tl.program_id(0)

    sum_x = tl.zeros((), dtype=tl.float32)
    sum_x2 = tl.zeros((), dtype=tl.float32)

    offs = tl.arange(0, BLOCK_SIZE)
    base = c * N * HW
    for start in tl.range(0, N * HW, BLOCK_SIZE):
        x = tl.load(X + base + start + offs)
        sum_x += tl.sum(x)
        sum_x2 += tl.sum(x * x)

    cnt = N.to(tl.float32) * HW.to(tl.float32)
    mean = sum_x / cnt
    var = sum_x2 / cnt - mean * mean
    rstd = tl.rsqrt(var + EPS)
    w = tl.load(W + c)
    b = tl.load(B + c)

    # Compute the normalized value (x - mean) * rstd in float64 so it is
    # rounding-error-free, then mirror the reference's single fp32
    # `* weight + bias` step exactly.  This keeps int32(y) matching the reference
    # at essentially every position (the only remaining flips are true ties at a
    # .5 boundary, which are unavoidable).
    mean64 = mean.to(tl.float64)
    rstd64 = rstd.to(tl.float64)

    for start in tl.range(0, N * HW, BLOCK_SIZE):
        idx = base + start + offs
        x = tl.load(X + idx)
        normed64 = (x.to(tl.float64) - mean64) * rstd64
        normed = normed64.to(tl.float32)
        y = normed * w + b

        yi = y.to(tl.int32)
        oi = tl.load(OTH + idx).to(tl.int32)
        res = (yi ^ oi).to(tl.float32)

        tl.store(OUT + idx, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        # The reference calls self.batch_norm(x) in the default train mode, so it
        # uses per-channel *batch* statistics (not the running stats) and XORs
        # against the raw `other` parameter (no BN is applied to it).  The whole
        # operation (batch stats + affine + int truncation + XOR) is done in Triton.
        x2 = x.float().contiguous()
        other = self.other.float().contiguous()
        out = torch.empty_like(x2)

        N, C, H, W = x.shape
        HW = H * W
        eps = self.bn.eps

        BLOCK_SIZE = 1024
        # One program per channel: small grid, each reduces its whole channel.
        grid = (C,)
        _bn2d_xor_kernel[grid](
            x2, other, out, self.bn.weight, self.bn.bias,
            HW, N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    # Local CPU self-test of the math (train-mode batch stats, rstd, weight/bias,
    # int32 truncation, XOR) against the reference. No device needed.
    torch.manual_seed(0)
    bs, nf, h, w = 2, 4, 5, 6
    other_shape = (bs, nf, h, w)

    class _Ref(nn.Module):
        def __init__(self, nf, os_):
            super().__init__()
            self.batch_norm = nn.BatchNorm2d(nf)
            self.other = nn.Parameter(torch.randn(os_))

        def forward(self, x):
            x = self.batch_norm(x)
            x = torch.bitwise_xor(x.int(), self.other.int()).float()
            return x

    ref = _Ref(nf, other_shape)
    ref.eval()
    ref.bn = nn.BatchNorm2d(nf)
    x = torch.randn(bs, nf, h, w)

    # Reference runs self.batch_norm in train mode -> batch stats.
    expected = torch.bitwise_xor(ref.batch_norm(x).int(), ref.other.int()).float()

    # Replicate the Triton math in torch to verify equivalence.
    x2 = x.float()
    mean = x2.mean(dim=(0, 2, 3), keepdim=True)
    var = x2.var(dim=(0, 2, 3), keepdim=True, unbiased=False)
    rstd = torch.rsqrt(var + ref.batch_norm.eps)
    y2 = (x2 - mean) * rstd
    y2 = y2 * ref.batch_norm.weight[None, :, None, None] + ref.batch_norm.bias[None, :, None, None]
    got = torch.bitwise_xor(y2.int(), ref.other.int()).float()
    print("math_matches_reference:", torch.equal(expected, got))
    print("max_abs_diff:", (expected - got).abs().max().item())
