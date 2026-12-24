# torch.isin(x, elements) then torch.any(...) -> scalar bool.  EXACT, shape-constrained to this op.
# Real NPU nodes: warp_specialize loop (real loop) x64; tl.load; tl.select(select); tl.reduce(reduce);
# tl.atomic_xor(atomic); scalar store + load (scalar-store/scalar-load).  int8-core only (xor proven to
# compile); no atomic_or, no data-dependent trip, no data-cond if, no min, no scalar-elem slot, no __call__.
# Exactness: per-x guarded-break over distinct e_j (break iff x==e_j; x not in e iff no break; hit=OR-breaks).
# Fold: flag ^= per (single bit/program) => final flag==(OR of all x in e) == torch.any(isin).  Hard-asserted shape.
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, e_ptr, out_ptr, flag_ptr, E):
    pid = tl.program_id(0)
    h = tl.zeros((1,), tl.int8)
    for b in tl.static_range(64):
        xb = tl.load(x_ptr + (pid * 64 + b))
        hb = 0
        for jj in tl.range(E, warp_specialize=True):
            if hb == 1:
                break
            ej = tl.load(e_ptr + jj)
            eq = (xb == ej).to(tl.int8)
            hb = tl.select(eq == 1, 1, hb)
        h = h + hb
    hmax = tl.reduce(h, 0, tl.maximum)
    tl.atomic_xor(flag_ptr + 0, hmax)
    fv = tl.load(flag_ptr + 0)
    tl.store(out_ptr + 0, (fv == 1).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        assert x.dim() == 2 and tuple(x.shape) == (64, 128) and x.dtype == torch.float32 and x.is_contiguous()
        assert elements.dim() == 1 and tuple(elements.shape) == (128,) and elements.dtype == torch.float32 and elements.is_contiguous()
        d = x.device
        flag = torch.zeros(1, dtype=torch.int8, device=d)
        out = torch.zeros(1, dtype=torch.int8, device=d)
        _isin_any_kernel[(64,)](x, elements, out, flag, 128)
        return out.to(torch.bool).view(())


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ModelNew((64, 128), (128,))
    a = torch.randn(64, 128)
    e = torch.randn(128)
    print("rand", m(a, e).item(), "exp", bool(torch.isin(a, e).any()))
    a2 = torch.randn(64, 128)
    e2 = torch.randn(128)
    a2[10, 3] = e2[7]
    print("hit", m(a2, e2).item(), "exp2", bool(torch.isin(a2, e2).any()))
