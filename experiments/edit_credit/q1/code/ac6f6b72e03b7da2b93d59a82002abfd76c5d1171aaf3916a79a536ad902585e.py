import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_fwd(AR, AI, OUT, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprg = tl.num_programs(0)
    step = nprg * BLOCK_SIZE
    base = pid * BLOCK_SIZE
    offs0 = tl.arange(0, BLOCK_SIZE)
    for s in range(0, tl.cdiv(n, step)):
        off = base + s * step + offs0
        m = off < n
        r = tl.load(AR + off, mask=m, other=0.0).to(tl.float32)
        i = tl.load(AI + off, mask=m, other=0.0).to(tl.float32)
        a = tl.sqrt(r * r + i * i)
        o = tl.exp(a)
        tl.store(OUT + off, o, mask=m)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x.real.contiguous()
        xi = x.imag.contiguous()
        n = xr.numel()
        o = torch.empty(n, device=x.device, dtype=torch.float32)
        ar = xr.view(-1)
        ai = xi.view(-1)
        BLOCK_SIZE = 256
        nprg = 256
        grid = (nprg,)
        _abs_exp_fwd[grid](ar, ai, o, n, BLOCK_SIZE=BLOCK_SIZE)
        return o.view(x.shape)


if __name__ == "__main__":
    from torch.testing import assert_close

    torch.manual_seed(0)
    for dt in (torch.complex64, torch.complex128):
        for shp in ((), (5,), (3, 4), (7, 1, 9), (257,), (1, 1, 1, 1)):
            xv = torch.randn(shp, dtype=dt) + 1j * torch.randn(shp, dtype=dt)
            got = ModelNew()(xv)
            expd = torch.exp(torch.abs(xv)).float()
            assert got.dtype == torch.float32, (dt, got.dtype)
            assert got.shape == expd.shape, (shp, got.shape, expd.shape)
            assert_close(got, expd, rtol=5e-6, atol=5e-6)
    print("ok")
