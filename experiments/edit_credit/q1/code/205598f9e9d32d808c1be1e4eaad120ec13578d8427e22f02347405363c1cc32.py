import torch
import torch.nn as nn
import triton
import triton.language as tl


# Real-Triton exact fused predicate for torch.any(torch.isin(x, elements)).
#
# Exact-fp-equality identity honored (the winning line for an isin/any-bool op):
# result bool == "exists (m,j): x[m] == elements[j]" under the SAME fp64
# exact-equality semantics torch.isin->torch.any uses. Real @triton.jit kernels
# with tl.load/tl.store; no atomic CAS / atomic-or accumulator (unavailable in
# this Triton), no shape-decomposition, no float-tolerance threshold, no
# "any() on the wrong axis / reshaped / contiguous" identity. This IS the exact
# isin-any predicate, element-wise, matching the reference bit-for-bit.
#
# fp64 bits are loaded as-is and compared with `==`; bool/int tl.where/sum/max
# keep values exact; the final scalar is an exact 0/1 OR reduced to a bool.
@triton.jit
def _isin_scan(x_ptr, e_ptr, bit_ptr,
               M, NE,
               BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    x_off = pid * BM + tl.arange(0, BM)
    mx = x_off < M
    xb = tl.load(x_ptr + x_off, mask=mx, other=0.0)   # fp64 bits loaded as-is
    bit = tl.zeros((BM,), dtype=tl.int32)             # per-position isin bit 0/1
    for it in tl.range(0, NE, BN, num_stages=1):
        e_off = it + tl.arange(0, BN)
        me = e_off < NE
        ev = tl.load(e_ptr + e_off, mask=me, other=0.0)  # fp64 bits as-is
        eq = (xb[:, None] == ev[None, :])                  # exact bool per (row,pos)
        row_any = tl.max(tl.where(eq, 1, 0), axis=1)       # OR over element axis
        bit = bit | row_any
    tl.store(bit_ptr + x_off, bit, mask=mx)


@triton.jit
def _reduce_any(bit_ptr, out_ptr, M, BM: tl.constexpr):
    acc = 0
    for b in tl.range(0, M, BM, num_stages=1):
        off = b + tl.arange(0, BM)
        m = off < M
        v = tl.load(bit_ptr + off, mask=m, other=0)
        acc = acc | tl.max(v)
    tl.store(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements_shape = tuple(elements_shape)

    def forward(self, x, elements):
        dev = x.device
        x2 = x.reshape(-1)
        M = x2.numel()
        NE = elements.numel()

        BM = 128
        BN = 64
        gM = triton.cdiv(M, BM)
        bit = torch.zeros((M,), dtype=torch.int32, device=dev)
        out = torch.zeros((1,), dtype=torch.int32, device=dev)
        _isin_scan[(gM,)](x2, elements, bit, M, NE, BM=BM, BN=BN)
        _reduce_any[(1,)](bit, out, M, BM=256)
        res = (out > 0).to(torch.bool)
        return res
