import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(X, A, B, Y, N, BLOCK_SIZE: tl.constexpr):
    # elementwise affine: y[i] = (x[i] - a) * b
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A)
    b = tl.load(B)
    x = tl.load(X + offs, mask=mask)
    y = (x - a) * b
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = torch.as_tensor(x)
        a = torch.as_tensor(self.a)
        b = torch.as_tensor(self.b)

        xc = x.contiguous()
        flat = xc.reshape(-1)
        total = flat.shape[0]
        out = torch.empty_like(flat)
        # single fixed program, dynamic block covering the whole (flat) tensor
        BLOCK = triton.next_power_of_2(total)
        _affine_kernel[(1,)](flat, a, b, out, total, BLOCK_SIZE=BLOCK)
        return out.reshape(xc.shape)
