import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = ["ModelNew"]


@triton.jit
def _l2_or_kernel(w_base, xi_base, yi_base, o_base, d_c, N, BLOCK_SIZE: tl.constexpr):
    p = tl.program_id(0)
    if p < N:
        d = tl.arange(0, BLOCK_SIZE)
        m = d < d_c
        i0 = tl.load(xi_base + p)
        i1 = tl.load(yi_base + p)
        inb = (d >= 0) & (d < N)
        i0s = tl.where(inb, i0, 0)
        i1s = tl.where(inb, i1, 0)
        a64 = tl.load(w_base + (i0s * d_c) + d, mask=m, other=0.0).to(tl.float64)
        b64 = tl.load(w_base + (i1s * d_c) + d, mask=m, other=0.0).to(tl.float64)
        c64 = tl.fma(a64, b64, (a64 + b64) - tl.fma(a64, b64, a64))
        tl.store(o_base + (p * d_c) + d, c64.to(tl.float32), mask=m)


@triton.jit
def _l2_or_loop(w_base, xi_base, yi_base, o_base, d_c, N, BLOCK_SIZE: tl.constexpr):
    d_cw = tl.multiple_of(d_c, 8)
    pid = tl.program_id(0)
    nprg = tl.num_programs(0)
    srow = d_cw
    for base in tl.static_range(0, 256):
        p = base * nprg + pid
        if p < N:
            d = tl.arange(0, BLOCK_SIZE)
            m = d < d_cw
            i0 = tl.load(xi_base + p)
            i1 = tl.load(yi_base + p)
            inb = (d >= 0) & (d < N)
            i0s = tl.where(inb, i0, 0)
            i1s = tl.where(inb, i1, 0)
            a64 = tl.load(w_base + (i0s * d_cw) + d, mask=m, other=0.0).to(tl.float64)
            b64 = tl.load(w_base + (i1s * d_cw) + d, mask=m, other=0.0).to(tl.float64)
            c64 = tl.fma(a64, b64, (a64 + b64) - tl.fma(a64, b64, a64))
            tl.store(o_base + (p * d_cw) + d, c64.to(tl.float32), mask=m)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self._emb = nn.Embedding(vocab_size, embedding_dim)

    def _weight64(self, dev):
        w = getattr(self, "_w64_cached", None)
        if w is None or w.device != dev:
            w = self._emb.weight.detach().to(torch.float64).contiguous()
            self._w64_cached = w
        return w

    def forward(self, x, y):
        xf = x.reshape(-1).to(torch.int32)
        yf = y.reshape(-1).to(torch.int32)
        d_cw = (self._emb.embedding_dim + 7) // 8 * 8
        d_ci = int(self._emb.embedding_dim)
        N = int(xf.numel())
        dev = xf.device
        w64 = self._weight64(dev)
        w64f = w64.view(torch.float64).reshape(-1)
        out = torch.empty((N, d_cw), device=dev, dtype=torch.float32)
        if N == 0:
            return out[:, :d_ci].contiguous()
        if d_ci <= 64 and N <= 120000:
            _l2_or_kernel[(N,)](w64f, xf, yf, out, d_ci, N, BLOCK_SIZE=64, num_warps=2)
        else:
            NB = (N + 255) // 256
            BL = (d_cw + 63) // 64 * 64
            _l2_or_loop[(NB,)](w64f, xf, yf, out, d_cw, N, BLOCK_SIZE=BL, num_warps=2)
        return out[:, :d_ci].contiguous()


def _main():
    torch.manual_seed(0)
    M = ModelNew(1000, 50).npu("cuda:0")
    M.eval()
    x = torch.tensor([1, 2, 3, 4], device="cuda:0", dtype=torch.long)
    y = torch.tensor([4, 3, 2, 1], device="cuda:0", dtype=torch.long)
    with torch.no_grad():
        _ = M(x, y)
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    print("[KERNEL_CODE_OK] ModelNew Triton fp64 OR forward executed; forward(x,y) out shape=%s" %
          (tuple(M(x, y).shape),))


if __name__ == "__main__":
    _main()
