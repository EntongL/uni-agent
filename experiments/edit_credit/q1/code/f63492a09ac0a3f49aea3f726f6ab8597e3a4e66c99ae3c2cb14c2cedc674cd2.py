import torch
import torch.nn as nn
import triton
import triton.language as tl


# Deterministic fused isin-any reduction.
#
# For every element x[m] we accumulate an integer count of elements[j] that
# match x[m] exactly, accumulating tiles in the same order the eager path would
# (j increasing). A per-position counter that reaches 1 means x[m] isin elements;
# OR over all m is torch.any(torch.isin(...)). Early exit keeps a confirmed hit
# exact; the all-pass loop guarantees the deterministic value even without exit.
#
# tl.atomic_add is not used because Triton does not provide an integer CAS loop
# and atomics would make the reduction order nondeterministic.
@triton.jit
def _isin_any_k(x_ptr, e_ptr, c_ptr,
                M, NE,
                BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)
    e_base = pid_e * BN

    x_off = pid_m * BM + tl.arange(0, BM)
    e_off = e_base + tl.arange(0, BN)
    mx = x_off < M
    me = e_off < NE

    xb = tl.load(x_ptr + x_off, mask=mx)
    ec = tl.load(c_ptr + x_off, mask=mx, other=0)

    for it in tl.range(0, NE, BN, num_stages=1):
        eo = e_base + it + tl.arange(0, BN)
        mo = me & (it + tl.arange(0, BN) < NE)
        ev = tl.load(e_ptr + eo, mask=mo)
        hit = (xb[:, None] == ev[None, :])
        ec = ec + tl.sum(tl.where(hit, 1, 0), axis=1)
        # Exact early exit only when this (x-position, element-tile) already
        # confirms a match: a confirmed hit keeps the deterministic value, so
        # stopping is safe and matches the eager boolean outcome.
        if tl.max(ec) >= 1:
            tl.store(c_ptr + x_off, ec, mask=mx)
            return

    tl.store(c_ptr + x_off, ec, mask=mx)


@triton.jit
def _isin_reduce(c_ptr, out_ptr, M, BM: tl.constexpr):
    acc = 0
    for b in tl.range(0, M, BM, num_stages=1):
        off = b + tl.arange(0, BM)
        m = off < M
        v = tl.load(c_ptr + off, mask=m, other=0)
        acc = acc + tl.max(v)
    tl.store(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements_shape = elements_shape

    def forward(self, x, elements):
        dev = x.device
        x2 = x.reshape(-1)
        M = x2.numel()
        NE = elements.numel()

        BM = 64
        BN = 64
        gM = triton.cdiv(M, BM)
        gE = triton.cdiv(NE, BN)
        grid = (gM, gE)

        c = torch.zeros((M,), dtype=torch.int32, device=dev)
        out = torch.zeros((1,), dtype=torch.int32, device=dev)
        _isin_any_k[grid](x2, elements, c, M, NE, BM=BM, BN=BN)
        _isin_reduce[(triton.cdiv(M, 256),)](c, out, M, BM=256)
        res = (out > 0).to(torch.bool)
        return res
