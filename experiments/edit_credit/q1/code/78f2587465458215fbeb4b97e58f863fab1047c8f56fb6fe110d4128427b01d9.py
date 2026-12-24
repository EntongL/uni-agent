import torch
import triton
import triton.language as tl


@triton.jit
def _sub_scalar_kernel(x_ptr, a_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    a = tl.load(a_ptr)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = x - a
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _mul_scalar_kernel(x_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.load(b_ptr)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        if numel == 0:
            return x.clone()

        a = self.a.contiguous()
        b = self.b.contiguous()
        a = a.reshape(-1)
        b = b.reshape(-1)

        a0 = a[0]
        b0 = b[0]
        numel_a = a.numel()
        numel_b = b.numel()

        if numel_a <= 1 and numel_b <= 1:
            BLOCK = 1024
            N = numel
            t1 = torch.empty_like(x)
            t2 = torch.empty_like(x)
            grid = (triton.cdiv(N, BLOCK),)
            _sub_scalar_kernel[grid](x, a, t1, N, BLOCK_SIZE=BLOCK)
            _mul_scalar_kernel[grid](t1, b, t2, N, BLOCK_SIZE=BLOCK)
            return t2.reshape(x.shape)

        # general broadcast: (x - a) * b
        shape = list(x.shape)
        # broadcast a to x shape
        sa = list(a.shape)
        while len(sa) < len(shape):
            sa = [1] + sa
        sb = list(b.shape)
        while len(sb) < len(shape):
            sb = [1] + sb
        a_b = a.reshape(sa)
        b_b = b.reshape(sb)
        res = (x - a_b) * b_b
        return res.reshape(shape)


if __name__ == "__main__":
    a = torch.tensor(3.0)
    b = torch.tensor(2.0)
    m = ModelNew(a, b)
    x = torch.tensor(10.0)
    out = m(x)
    ref = (x - a) * b
    print("out", out, "ref", ref, "ok", torch.allclose(out, ref))
    xv = torch.randn(4, 8)
    outv = m(xv)
    refv = (xv - a) * b
    print("vec ok", torch.allclose(outv, refv))
