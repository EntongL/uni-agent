import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # 1D scalar reduction: launched with a single program, loops tiles.
    m = float("inf")
    offs = tl.arange(0, BLOCK_SIZE)
    for base in tl.range(0, N, BLOCK_SIZE):
        idx = base + offs
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask)
        m = tl.minimum(m, tl.min(vals))
    rad = m * (3.141592653589793 / 180.0)
    tl.store(out_ptr, rad)


@triton.jit
def _div_scalar_kernel(rad_ptr, out_ptr, ratio):
    v = tl.load(rad_ptr)
    tl.store(out_ptr, v / ratio)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        N = x.numel()
        block_size = 256
        if N < block_size:
            block_size = max(1, triton.next_power_of_2(N))
        rad = torch.empty(1, dtype=torch.float32, device=x.device)
        out = torch.empty((), dtype=torch.float32, device=x.device)
        if N > 0:
            _min_deg2rad_kernel[(1,)](x, rad, N, BLOCK_SIZE=block_size)
            _div_scalar_kernel[(1,)](rad, out, self.reduction_ratio)
        else:
            out.fill_(float("nan"))
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(100)
    m = ModelNew(100, 5.0)
    ref = torch.deg2rad(torch.min(x)) / 5.0
    got = m(x)
    print("ref", ref.item(), "got", got.item(), "diff", abs(ref - got).item())
