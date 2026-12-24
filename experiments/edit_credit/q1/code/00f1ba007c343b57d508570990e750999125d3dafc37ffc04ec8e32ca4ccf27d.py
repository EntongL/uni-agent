import torch
import triton
import triton.language as tl


@triton.jit
def _sub_polar_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # a, b are [32, 2, 8, 8]
    # a_sub = a - b, shape [32, 2, 8, 8]
    # torch.polar(a_sub[:, 0], a_sub[:, 1]) = r * exp(i*theta)
    # where r = a_sub[:, 0], theta = a_sub[:, 1]
    # result: real = r * cos(theta), imag = r * sin(theta)
    # output is complex [32, 8, 8], N = 2048
    batch = offs // 64
    rest = offs % 64
    base = batch * 128 + rest
    a0 = tl.load(a_ptr + base, mask=mask, other=0.0)
    b0 = tl.load(b_ptr + base, mask=mask, other=0.0)
    a1 = tl.load(a_ptr + base + 64, mask=mask, other=0.0)
    b1 = tl.load(b_ptr + base + 64, mask=mask, other=0.0)
    r = a0 - b0
    theta = a1 - b1
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    # complex64 interleaved layout
    tl.store(out_ptr + offs * 2, real, mask=mask)
    tl.store(out_ptr + offs * 2 + 1, imag, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        N = a.shape[0] * a.shape[2] * a.shape[3]  # 2048
        buf = torch.empty(2 * N, dtype=torch.float32, device=a.device)
        BLOCK = 256
        grid = (N // BLOCK,)
        _sub_polar_kernel[grid](a, b, buf, N, BLOCK=BLOCK)
        out = buf.view(torch.complex64).view(a.shape[0], a.shape[2], a.shape[3])
        return out
