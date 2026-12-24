import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_kernel(input_glu_ptr, logits_ptr, targets_ptr,
                          glu_out_ptr, final_loss_ptr,
                          num_features, total_pairs, total_bce,
                          BLOCK_SIZE_GLU: tl.constexpr,
                          BLOCK_SIZE_BCE: tl.constexpr):
    pid = tl.program_id(0)

    # GLU: all programs process their tile
    glu_offsets = pid * BLOCK_SIZE_GLU + tl.arange(0, BLOCK_SIZE_GLU)
    glu_mask = glu_offsets < total_pairs

    batch_idx = glu_offsets // num_features
    feat_idx = glu_offsets % num_features

    x_off = batch_idx * (2 * num_features) + feat_idx
    g_off = batch_idx * (2 * num_features) + num_features + feat_idx

    x_val = tl.load(input_glu_ptr + x_off, mask=glu_mask, other=0.0)
    g_val = tl.load(input_glu_ptr + g_off, mask=glu_mask, other=0.0)

    sig = 1.0 / (1.0 + tl.exp(-g_val))
    tl.store(glu_out_ptr + glu_offsets, x_val * sig, mask=glu_mask)

    # BCE: program 0 computes mean BCEWithLogitsLoss
    if pid == 0:
        running_sum = tl.zeros((), dtype=logits_ptr.dtype.element_ty)
        for s in range(0, total_bce, BLOCK_SIZE_BCE):
            bce_off = s + tl.arange(0, BLOCK_SIZE_BCE)
            bce_m = bce_off < total_bce
            lv = tl.load(logits_ptr + bce_off, mask=bce_m, other=0.0)
            tv = tl.load(targets_ptr + bce_off, mask=bce_m, other=0.0)
            alv = tl.abs(lv)
            elem = tl.maximum(lv, 0.0) - lv * tv + tl.log(tl.exp(-alv) + 1.0)
            running_sum += tl.sum(tl.where(bce_m, elem, 0.0))
        tl.store(final_loss_ptr, running_sum / total_bce)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B = logits.shape[0]
        nf = self.num_features
        total_pairs = B * nf
        total_bce = logits.numel()

        lf = logits.contiguous()
        tf = targets.contiguous()
        gf = input_glu.contiguous()

        glu_out = torch.empty(B, nf, device=input_glu.device, dtype=input_glu.dtype)
        loss_out = torch.empty((), device=logits.device, dtype=logits.dtype)

        BS_GLU = 128
        BS_BCE = 128
        grid = (triton.cdiv(total_pairs, BS_GLU),)

        _fused_bce_glu_kernel[grid](
            gf, lf, tf,
            glu_out, loss_out,
            nf, total_pairs, total_bce,
            BLOCK_SIZE_GLU=BS_GLU,
            BLOCK_SIZE_BCE=BS_BCE,
        )

        return loss_out, glu_out
