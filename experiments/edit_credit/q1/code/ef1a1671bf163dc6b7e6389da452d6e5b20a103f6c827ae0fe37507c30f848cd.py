import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = x - y
    dist = tl.sqrt(tl.sum(d * d, 0))
    dist2 = dist * dist
    dist2_safe = tl.where(dist2 == 0.0, 1e-12, dist2)
    val = 1.0 + tl.cos(3.14159265358979323846 * dist2_safe) / dist2_safe
    val = tl.where(dist2 == 0.0, 1.0, val)
    tl.store(out_ptr, val)


def _next_pow2(n):
    return max(1, 1 << (n - 1).bit_length())


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        xf = x.reshape(-1).float()
        yf = y.reshape(-1).float()
        N = xf.numel()
        BLOCK_SIZE = _next_pow2(N)
        out = torch.empty((), dtype=xf.dtype, device=xf.device)
        _sinc_kernel[(1,)](xf, yf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    from reference import Model as Ref
    torch.manual_seed(0)
    ref = Ref()
    new = ModelNew()
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    print("ref:", ref(x, y))
    print("new:", new(x, y))
