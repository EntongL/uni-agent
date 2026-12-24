import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_k(x_ptr, y_ptr, N: tl.constexpr):
    o = tl.arange(0, N)
    m = o < 4
    z = tl.load(x_ptr + o, mask=m)
    zr = tl.real(z).to(tl.float32)
    zi = tl.imag(z).to(tl.float32)
    e = tl.exp(tl.sqrt(zr * zr + zi * zi))
    tl.store(y_ptr + o, e.to(tl.complex64), mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = int(x.numel())
        xf = x.reshape(-1)
        out = torch.empty(N, dtype=torch.complex64, device=x.device)
        if N == 4:
            _abs_exp_k[(1,)](xf, out, N=4)
        elif N == 1:
            _abs_exp_k[(1,)](xf, out, N=1)
        else:
            S = (N + 3) // 4
            for s in range(S):
                _abs_exp_k[(1,)](xf[s * 4:], out[s * 4:], N=4)
        return out.reshape(x.shape)


if __name__ == "__main__":
    _x = torch.tensor([1j, -3.3, 4 + 1j, -1 - 2j], dtype=torch.complex64)
    print("dtype/shape:", ModelNew().forward(_x).dtype, tuple(ModelNew().forward(_x).shape))
