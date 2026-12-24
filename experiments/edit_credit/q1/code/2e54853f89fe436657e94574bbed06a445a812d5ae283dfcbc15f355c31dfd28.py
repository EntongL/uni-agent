import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_loss_kernel(logits_ptr, targets_ptr, out_elem_ptr, n,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    z = tl.load(targets_ptr + offs, mask=mask, other=0.0)
    abs_x = tl.abs(x)
    # numerical stability: max(x,0) - x*z + ln(1+exp(-|x|))
    elem_loss = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-abs_x))
    tl.store(out_elem_ptr + offs, elem_loss, mask=mask)


@triton.jit
def _sum_reduce_kernel(elem_ptr, scalar_out_ptr, n,
                       BLOCK_SIZE: tl.constexpr):
    # one program sums all n elements
    total = tl.zeros((BLOCK_SIZE,), dtype=elem_ptr.dtype.element_ty)
    for start in range(0, n, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        m = idx < n
        v = tl.load(elem_ptr + idx, mask=m, other=0.0)
        total = total + v
    s = tl.sum(total, axis=0)
    mean = s / tl.cast(n, elem_ptr.dtype.element_ty)
    tl.store(scalar_out_ptr, mean)


@triton.jit
def _glu_forward_kernel(in_ptr, out_ptr, nf, total_out,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_out
    # linearize: out_idx -> (row, col) where row=out_idx//nf, col=out_idx%nf
    row = offs // nf
    col = offs % nf
    in_base = row * (2 * nf)
    a = tl.load(in_ptr + in_base + col, mask=mask, other=0.0)
    b = tl.load(in_ptr + in_base + nf + col, mask=mask, other=0.0)
    res = a * tl.sigmoid(b)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B, _ = logits.shape
        nf = self.num_features
        dev = logits.device
        dt = logits.dtype

        n_bce = logits.numel()  # B*1 = B
        # 1) elementwise BCE
        bce_elem = torch.empty((n_bce,), device=dev, dtype=dt)
        BS1 = 64
        _bce_loss_kernel[(triton.cdiv(n_bce, BS1),)](
            logits, targets, bce_elem, n_bce, BLOCK_SIZE=BS1)

        # 2) reduce mean -> 0-dim
        loss_0d = torch.empty((), device=dev, dtype=dt)
        BS2 = 64
        _sum_reduce_kernel[(1,)](bce_elem, loss_0d, n_bce, BLOCK_SIZE=BS2)

        # 3) GLU
        total_out = B * nf
        glu_out = torch.empty((B, nf), device=dev, dtype=dt)
        BS3 = 128
        _glu_forward_kernel[(triton.cdiv(total_out, BS3),)](
            input_glu, glu_out, nf, total_out, BLOCK_SIZE=BS3)

        return loss_0d, glu_out
