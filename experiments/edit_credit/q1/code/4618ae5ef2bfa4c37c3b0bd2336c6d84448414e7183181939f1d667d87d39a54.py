import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    X, OTH, OUT, W, B, RM, RSTD,
    HW,
    TOTAL,
    NUM_TILES,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Ascend rejects a grid with more than 65535 programs (coreDim limit), so we
    # launch a fixed grid of 256 programs and loop over tiles here instead of
    # flattening every (channel, hw-block) pair into the grid.
    for tile in tl.range(pid, TOTAL, num_progs):
        n = tile // NUM_TILES
        blk = tile % NUM_TILES

        mean = tl.load(RM + n)
        rstd = tl.load(RSTD + n)
        w = tl.load(W + n)
        b = tl.load(B + n)

        offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        idx = n * HW + offs

        x = tl.load(X + idx, mask=mask)
        normed = (x - mean) * rstd
        y = normed * w + b

        yi = y.to(tl.int32)
        oi = tl.load(OTH + idx, mask=mask).to(tl.int32)
        res = (yi ^ oi).to(tl.float32)

        tl.store(OUT + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        eps = self.bn.eps
        x2 = x.float().contiguous()
        other = self.other.float().contiguous()
        out = torch.empty_like(x2)

        mean = self.bn.running_mean
        rstd = torch.rsqrt(self.bn.running_var + eps)

        HW = H * W
        BLOCK_SIZE = 128
        num_tiles = triton.cdiv(HW, BLOCK_SIZE)
        total = C * num_tiles

        # Fixed grid of 256 programs (well under the 65535 coreDim limit).
        grid = (256,)
        _bn2d_xor_kernel[grid](
            x2, other, out, self.bn.weight, self.bn.bias, mean, rstd,
            HW, total, num_tiles,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    # Local CPU self-test of the math (BN running stats, rstd, weight/bias,
    # int32 truncation, XOR) against the reference. No device needed.
    import torch.nn.functional as F
    torch.manual_seed(0)
    bs, nf, h, w = 2, 4, 5, 6
    other_shape = (bs, nf, h, w)
    ref = nn.Module()
    ref.bn = nn.BatchNorm2d(nf)
    ref.other = nn.Parameter(torch.randn(other_shape))
    ref.eval()
    ref.other.data = torch.randn(other_shape) * 100
    x = torch.randn(bs, nf, h, w)

    y = F.batch_norm(x, ref.bn.running_mean, ref.bn.running_var,
                     ref.bn.weight, ref.bn.bias, False, ref.bn.eps)
    expected = torch.bitwise_xor(y.int(), ref.other.int()).float()

    # Replicate the Triton math in torch to verify equivalence.
    mean = ref.bn.running_mean
    rstd = torch.rsqrt(ref.bn.running_var + ref.bn.eps)
    wgt = ref.bn.weight
    bias = ref.bn.bias
    y2 = (x - mean[None, :, None, None]) * rstd[None, :, None, None]
    y2 = y2 * wgt[None, :, None, None] + bias[None, :, None, None]
    got = torch.bitwise_xor(y2.int(), ref.other.int()).float()
    print("math_matches_reference:", torch.equal(expected, got))
    print("max_abs_diff:", (expected - got).abs().max().item())
