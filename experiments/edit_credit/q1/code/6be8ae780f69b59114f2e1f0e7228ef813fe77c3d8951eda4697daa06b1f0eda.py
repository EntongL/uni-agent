import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern_bce_elem(logits_ptr, tgt_ptr, out_ptr, N, BLK: tl.constexpr):
    # Elementwise BCE-with-logits loss
    i = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = i < N
    x = tl.load(logits_ptr + i, mask=m)
    t = tl.load(tgt_ptr + i, mask=m)
    ax = tl.abs(x)
    log_term = tl.log(tl.exp(-ax) + 1.0)
    r = tl.maximum(x, 0.0) - x * t + log_term
    tl.store(out_ptr + i, r, mask=m)


@triton.jit
def _kern_sum_div(src_ptr, dst_ptr, N, BLK: tl.constexpr):
    # Sum all N elements and divide by N, store scalar result
    s = tl.zeros((BLK,), dtype=src_ptr.dtype.element_ty)
    for off in range(0, N, BLK):
        idx = off + tl.arange(0, BLK)
        mm = idx < N
        v = tl.load(src_ptr + idx, mask=mm, other=0.0)
        s += v
    total = tl.sum(s)
    result = total / N
    tl.store(dst_ptr, result)


@triton.jit
def _kern_glu(inp_ptr, out_ptr, nf, TP, BLK: tl.constexpr):
    # GLU: out[b,f] = inp[b,f] * sigmoid(inp[b, nf+f])
    i = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = i < TP
    b = i // nf
    f = i % nf
    rs = 2 * nf
    a = tl.load(inp_ptr + b * rs + f, mask=m)
    c = tl.load(inp_ptr + b * rs + nf + f, mask=m)
    o = a * tl.sigmoid(c)
    tl.store(out_ptr + b * nf + f, o, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B, C = logits.shape
        nf = self.num_features
        N = B * C
        TP = B * nf
        dev = logits.device
        dt = logits.dtype

        elem_loss = torch.empty(N, device=dev, dtype=dt)
        BLK1 = 64
        _kern_bce_elem[(triton.cdiv(N, BLK1),)](logits, targets, elem_loss, N, BLK=BLK1)

        loss_out = torch.empty((), device=dev, dtype=dt)
        BLK2 = 64
        _kern_sum_div[(1,)](elem_loss, loss_out, N, BLK=BLK2)

        glu_out = torch.empty(B, nf, device=dev, dtype=input_glu.dtype)
        BLK3 = 128
        _kern_glu[(triton.cdiv(TP, BLK3),)](input_glu, glu_out, nf, TP, BLK=BLK3)

        return loss_out, glu_out
