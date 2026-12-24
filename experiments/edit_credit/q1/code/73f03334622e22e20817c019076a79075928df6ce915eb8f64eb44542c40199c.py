import torch
import triton
import triton.language as tl


@triton.jit
def _fused_min_deg2rad_kernel(x_ptr, out_ptr, N, ratio,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    pid1 = tl.program_id(1)
    if pid1 == 0:
        # Scalar reduction branch: full-grid minimum, then deg2rad, then divide.
        # Single program writes out[0]; other programs leave it untouched.
        m = float("inf")
        offs = tl.arange(0, BLOCK_SIZE)
        for base in tl.range(0, N, BLOCK_SIZE):
            idx = base + offs
            mask = idx < N
            vals = tl.load(x_ptr + idx, mask=mask)
            m = tl.minimum(m, tl.min(vals))
        result = m * (3.141592653589793 / 180.0) / ratio
        tl.store(out_ptr, result)
    else:
        # Elementwise workers: fixed grid of 256, each loops tiles via num_programs.
        offs = tl.arange(0, BLOCK_SIZE)
        p0 = tl.num_programs(0)
        start = pid * BLOCK_SIZE
        for i in tl.range(0, tl.cdiv(N, p0 * BLOCK_SIZE)):
            base = start + i * (p0 * BLOCK_SIZE)
            idx = base + offs
            mask = idx < N
            vals = tl.load(x_ptr + idx, mask=mask)
            y = vals * (3.141592653589793 / 180.0) / ratio
            tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        block_size = 256
        if N < block_size:
            block_size = max(1, triton.next_power_of_2(N))
        _fused_min_deg2rad_kernel[(256, 1)](x, out, N, self.reduction_ratio,
                                            BLOCK_SIZE=block_size)
        return out[0]


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(100)
    m = ModelNew(100, 5.0)
    ref = torch.deg2rad(torch.min(x)) / 5.0
    got = m(x)
    print("ref", ref.item(), "got", got.item(), "diff", abs(ref - got).item())
