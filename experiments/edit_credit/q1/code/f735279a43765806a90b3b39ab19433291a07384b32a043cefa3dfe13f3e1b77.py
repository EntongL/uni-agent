import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    X, OTH, OUT, W, B, MEAN, RSTD,
    HW,
    SPC,
    NUM_TILES,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Ascend rejects a grid with more than 65535 programs (coreDim limit), so we
    # launch a fixed grid of 256 programs and loop over tiles here instead of
    # flattening every (channel, hw-block) pair into the grid.
    for tile in tl.range(pid, NUM_TILES, num_progs):
        n = tile // SPC
        blk = tile % SPC

        mean = tl.load(MEAN + n)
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
        # The reference calls self.batch_norm(x) in the default train mode, so it
        # uses per-channel *batch* statistics (not the running stats) and XORs
        # against the raw `other` parameter (no BN is applied to it).
        x2 = x.float().contiguous()
        other = self.other.float().contiguous()
        out = torch.empty_like(x2)

        eps = self.bn.eps
        batch_mean = x2.mean(dim=(0, 2, 3), keepdim=True)
        batch_var = x2.var(dim=(0, 2, 3), keepdim=True, unbiased=False)
        rstd = torch.rsqrt(batch_var + eps)

        N, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = 128
        spc = triton.cdiv(HW, BLOCK_SIZE)
        num_tiles = C * spc

        # Fixed grid of 256 programs (well under the 65535 coreDim limit).
        grid = (256,)
        _bn2d_xor_kernel[grid](
            x2, other, out, self.bn.weight, self.bn.bias, batch_mean, rstd,
            HW, spc, num_tiles,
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
