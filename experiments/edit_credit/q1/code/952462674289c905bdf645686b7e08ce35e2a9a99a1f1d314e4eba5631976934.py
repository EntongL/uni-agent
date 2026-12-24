import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, B, nf,
                BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # 2D grid: (cdiv(B, BLOCK_R), cdiv(nf, BLOCK_C))
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = r_offs < B
    c_mask = c_offs < nf
    mask2d = r_mask[:, None] & c_mask[None, :]

    # x_ptr is input_glu with shape (B, 2*nf), contiguous
    # For output[b, f] = x[b, f] * sigmoid(x[b, nf+f])
    row_idx = r_offs[:, None]  # (BLOCK_R, 1)
    col_idx = c_offs[None, :]  # (1, BLOCK_C)

    off_a = row_idx * (2 * nf) + col_idx
    off_b = row_idx * (2 * nf) + nf + col_idx

    a = tl.load(x_ptr + off_a, mask=mask2d, other=0.0)
    b = tl.load(x_ptr + off_b, mask=mask2d, other=0.0)

    result = a * tl.sigmoid(b)

    out_off = row_idx * nf + col_idx
    tl.store(out_ptr + out_off, result, mask=mask2d)


@triton.jit
def _bce_kernel(log_ptr, tgt_ptr, red_ptr, B,
                BLOCK_SIZE: tl.constexpr):
    # Single program: load all B elements, compute BCE mean, store scalar
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < B

    x = tl.load(log_ptr + offs, mask=mask, other=0.0)
    z = tl.load(tgt_ptr + offs, mask=mask, other=0.0)

    ax = tl.abs(x)
    terms = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-ax))
    terms = tl.where(mask, terms, 0.0)
    total = tl.sum(terms, axis=0)
    mean_loss = total / tl.cast(B, x.dtype)

    tl.store(red_ptr, mean_loss)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B, _ = logits.shape
        nf = self.num_features
        dev = logits.device
        dt = logits.dtype

        # GLU kernel
        BLOCK_R = 8
        BLOCK_C = triton.next_power_of_2(nf)
        grid_glu = (triton.cdiv(B, BLOCK_R), triton.cdiv(nf, BLOCK_C))
        glu_out = torch.empty((B, nf), device=dev, dtype=dt)
        _glu_kernel[grid_glu](input_glu, glu_out, B, nf,
                              BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)

        # BCE kernel
        BS_BCE = triton.next_power_of_2(B)
        loss_out = torch.empty((), device=dev, dtype=dt)
        _bce_kernel[(1,)](logits, targets, loss_out, B,
                          BLOCK_SIZE=BS_BCE)

        return loss_out, glu_out
