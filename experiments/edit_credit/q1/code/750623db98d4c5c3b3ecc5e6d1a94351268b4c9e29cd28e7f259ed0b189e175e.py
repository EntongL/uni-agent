import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_kernel(log_ptr, tgt_ptr, glu_in_ptr,
                          loss_ptr, glu_out_ptr,
                          B, nf,
                          BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_BCE: tl.constexpr):
    # Single kernel that computes both GLU and BCE
    # Grid: (cdiv(B, BLOCK_R), cdiv(nf, BLOCK_C))
    # Program (0, 0) also computes BCE loss

    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    # --- GLU part: all programs participate ---
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = r_offs < B
    c_mask = c_offs < nf
    mask2d = r_mask[:, None] & c_mask[None, :]

    row_idx = r_offs[:, None]  # (BLOCK_R, 1)
    col_idx = c_offs[None, :]  # (1, BLOCK_C)

    off_a = row_idx * (2 * nf) + col_idx
    off_b = row_idx * (2 * nf) + nf + col_idx

    a = tl.load(glu_in_ptr + off_a, mask=mask2d, other=0.0)
    b = tl.load(glu_in_ptr + off_b, mask=mask2d, other=0.0)

    glu_result = a * tl.sigmoid(b)

    out_off = row_idx * nf + col_idx
    tl.store(glu_out_ptr + out_off, glu_result, mask=mask2d)

    # --- BCE part: only program (0,0) computes and stores the loss ---
    if (pid_r == 0) and (pid_c == 0):
        bce_offs = tl.arange(0, BLOCK_BCE)
        bce_mask = bce_offs < B

        x = tl.load(log_ptr + bce_offs, mask=bce_mask, other=0.0)
        z = tl.load(tgt_ptr + bce_offs, mask=bce_mask, other=0.0)

        ax = tl.abs(x)
        terms = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-ax))
        terms = tl.where(bce_mask, terms, 0.0)
        total = tl.sum(terms, axis=0)
        mean_loss = total / tl.cast(B, x.dtype)

        tl.store(loss_ptr, mean_loss)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B, _ = logits.shape
        nf = self.num_features
        dev = logits.device
        dt = logits.dtype

        BLOCK_R = 8
        BLOCK_C = triton.next_power_of_2(nf)
        BLOCK_BCE = triton.next_power_of_2(B)

        grid = (triton.cdiv(B, BLOCK_R), triton.cdiv(nf, BLOCK_C))

        glu_out = torch.empty((B, nf), device=dev, dtype=dt)
        loss_out = torch.empty((), device=dev, dtype=dt)

        _fused_bce_glu_kernel[grid](
            logits, targets, input_glu,
            loss_out, glu_out,
            B, nf,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, BLOCK_BCE=BLOCK_BCE,
        )

        return loss_out, glu_out
