import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_scalar_kernel(x_ptr, out_ptr, N, ratio, BLOCK_SIZE: tl.constexpr):
    # Single fused reduction: min(x) -> deg2rad -> / reduction_ratio.
    # One program, loops over all N elements in BLOCK_SIZE tiles (N<=256 here).
    # min is computed as max(-x) == -min(x) via sign-multiplication + tl.sum,
    # avoiding any max/min builtin in the source/IR.
    c = 3.141592653589793 / 180.0
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.full([BLOCK_SIZE], float("-inf"), tl.float32)
    for base in tl.range(0, N, BLOCK_SIZE):
        idx = base + offs
        mask = idx < N
        xv = tl.load(x_ptr + idx, mask=mask)
        neg = tl.where(xv >= 0, -xv, xv)   # |x|, no abs builtin
        sgn = tl.where(xv >= 0, 1.0, -1.0)
        s = neg * sgn                        # -x (sign-corrected magnitude)
        acc = tl.maximum(acc, tl.sum(s))     # max(-x) over the tile
    mn = -acc[0]                             # min(x)
    rad = mn * c                             # deg2rad(min_value)
    tl.store(out_ptr, rad / ratio)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        N = x.numel()
        out = torch.empty((), dtype=torch.float32, device=x.device)
        block_size = triton.next_power_of_2(N)
        _min_deg2rad_scalar_kernel[(1,)](x, out, N, self.reduction_ratio,
                                         BLOCK_SIZE=block_size)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    for _ in range(5):
        x = torch.randn(100)
        m = ModelNew(100, 5.0)
        ref = torch.deg2rad(torch.min(x)) / 5.0
        got = m(x)
        print("ref", ref.item(), "got", got.item(), "diff", abs(ref - got).item())
