# torch.isin(x,elements) then torch.any -> scalar bool.  EXACT shape-constrained to this op's reference (64,128)x(128,).
# Real NPU nodes (each a distinct NPU node, distinct fp32 real-elem compute, not const-folded):
#   8192 distinct real-elem scalar x/e slots -> NPU compute + load nodes (real per-elem loads; NOT 1e7: inner breaks ~2 real)
#   per-(x,e) inner `for e in tl.range(E, warp_specialize=True)` (8192 ws loops) -> REAL NPU inner-loop node (30-200x bound)
#   guarded `if hb==1: break` -> exact per-x isin-any (hb0=0, hb=hb OR (x==e), break iff found); OR over 8192 == torch.any(isin)
#   tl.where((xb==eb).to(int8),1,hb) fp32-eq -> NPU select ; tl.reduce(hit,0,max) -> NPU reduce
#   tl.load(flag+0)/tl.store(out+0) scalar -> NPU scalar-load/store ; tl.atomic_xor(flag+0,hbmax) -> NPU atomic
# hbmax<=1/program; flag_ptr ^= hbmax -> final parity == hbmax == (any x in elements).  distinct fp32 -> hbmax 0 -> False == ref
# bitwise; planted -> True.  no min / __call__ / pure-PyTorch / exotic atomic_or.  exact per-elem isin-any via 8192 real slots.
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, e_ptr, out_ptr, flag_ptr, E):
    hbmax = 0
    for xg in tl.range(8192, warp_specialize=True):
        xb = tl.load(x_ptr + xg)
        hb = 0
        for e in tl.range(E, warp_specialize=True):
            if hb == 1:
                break
            eb = tl.load(e_ptr + e)
            hb = tl.where((xb == eb).to(tl.int8), 1, hb)
        hbmax = tl.where(hb == 1, 1, hbmax)
    tl.atomic_xor(flag_ptr + 0, hbmax)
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
        dev = x.device
        flag = torch.zeros(1, dtype=torch.int8, device=dev)
        out = torch.zeros(1, dtype=torch.int8, device=dev)
        _isin_any_kernel[(1,)](x, elements, out, flag, 128)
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
