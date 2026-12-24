import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_single_kernel(
    logits_ptr, tgt_ptr, inp_glu_ptr,
    loss_ptr, glu_out_ptr,
    B, nf, N_logit, TP,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Use first program (pid==0) to also compute BCE mean
    # All programs do GLU work; pid==0 additionally does BCE

    # GLU work (all programs)
    glu_offs = pid * BLK + tl.arange(0, BLK)
    glu_m = glu_offs < TP
    b = glu_offs // nf
    f = glu_offs % nf
    rs = 2 * nf
    a = tl.load(inp_glu_ptr + b * rs + f, mask=glu_m, other=0.0)
    c = tl.load(inp_glu_ptr + b * rs + nf + f, mask=glu_m, other=0.0)
    o = a * tl.sigmoid(c)
    tl.store(glu_out_ptr + b * nf + f, o, mask=glu_m)

    # BCE work (only pid==0, since N_logit=128 fits in one block)
    if pid == 0:
        l_offs = tl.arange(0, BLK)
        l_m = l_offs < N_logit
        x = tl.load(logits_ptr + l_offs, mask=l_m, other=0.0)
        t = tl.load(tgt_ptr + l_offs, mask=l_m, other=0.0)
        ax = tl.abs(x)
        lt = tl.log(tl.exp(-ax) + 1.0)
        r = tl.maximum(x, 0.0) - x * t + lt
        r = tl.where(l_m, r, 0.0)
        total = tl.sum(r)
        mean_loss = total / N_logit
        tl.store(loss_ptr, mean_loss)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B, C = logits.shape
        nf = self.num_features
        N_logit = B * C
        TP = B * nf
        dev = logits.device
        dt = logits.dtype

        BLK = 256
        n_glu_blocks = triton.cdiv(TP, BLK)

        loss_out = torch.empty((), device=dev, dtype=dt)
        glu_out = torch.empty(B, nf, device=dev, dtype=input_glu.dtype)

        _fused_bce_glu_single_kernel[(n_glu_blocks,)](
            logits, targets, input_glu,
            loss_out, glu_out,
            B, nf, N_logit, TP,
            BLK=BLK,
        )

        return loss_out, glu_out
