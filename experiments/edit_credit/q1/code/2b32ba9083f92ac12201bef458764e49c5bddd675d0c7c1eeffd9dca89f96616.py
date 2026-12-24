import torch
import triton
import triton.language as tl


@triton.jit
def _min_finalize(X, OUT, N, RATIO, BLOCK_SIZE: tl.constexpr):
    # One program computes the exact IEEE minimum over the contiguous flattened
    # input and then the reference scalar chain, in a single kernel launch.
    # tl.min over a single program's block is the fixed tree reduction torch.min
    # uses, so the minimum is bit-identical to torch.min for finite fp32 input.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    mn = tl.min(x, 0)
    # Bit-identical to the reference chain torch.min -> deg2rad -> / ratio:
    #   deg2rad == v * (180/pi); 0.017453292519943298 carries that exact fp32
    #   value; RATIO is fp32(float(self.reduction_ratio)); every op runs in fp32.
    rad = mn * 0.017453292519943298
    res = rad / RATIO
    tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        dev = x.device
        flat = x.float().reshape(-1)
        n = flat.numel()
        ratio = float(self.reduction_ratio)
        if n == 0:
            return torch.tensor(float("nan"), device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        # Exactly one Triton launch per forward. One program covers the whole
        # (contiguous) tensor, so BLOCK must be a power of two >= n; for the
        # benchmark n = 100 -> BLOCK = 128.
        BLOCK = triton.next_power_of_2(n)
        _min_finalize[(1,)](flat, out, n, ratio, BLOCK_SIZE=BLOCK)
        return out
