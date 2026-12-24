import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = (x - a) * b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        if N > 0:
            a = self.a.contiguous()
            b = self.b.contiguous()
            BLOCK = 1024
            grid = (triton.cdiv(N, BLOCK),)
            _affine_kernel[grid](x, a, b, out, N, BLOCK_SIZE=BLOCK)
        return out


if __name__ == "__main__":
    a = torch.tensor(3.0)
    b = torch.tensor(2.0)
    m = ModelNew(a, b)
    for x in [torch.tensor(10.0), torch.randn(4, 8), torch.randn(123)]:
        out = m(x)
        ref = (x - a) * b
        assert torch.allclose(out, ref), (out, ref)
    print("ok")
