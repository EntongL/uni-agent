import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_single_launch(logits_ptr, targets_ptr, glu_in_ptr,
                                 loss_out_ptr, glu_out_ptr,
                                 N_bce, M, K,
                                 NUM_MT, NUM_NT,
                                 BM: tl.constexpr, BN: tl.constexpr,
                                 BCE_BLK: tl.constexpr):
    pid = tl.program_id(0)

    # GLU tile mapping
    tile_n = pid % NUM_NT
    tile_m = pid // NUM_NT

    rm = tile_m * BM + tl.arange(0, BM)
    cn = tile_n * BN + tl.arange(0, BN)

    mm = rm < M
    mn = cn < K
    m2 = mm[:, None] & mn[None, :]

    s2k = 2 * K
    xv = tl.load(glu_in_ptr + rm[:, None] * s2k + cn[None, :], mask=m2, other=0.0)
    gv = tl.load(glu_in_ptr + rm[:, None] * s2k + (K + cn)[None, :], mask=m2, other=0.0)
    out_v = xv * tl.sigmoid(gv)
    tl.store(glu_out_ptr + rm[:, None] * K + cn[None, :], out_v, mask=m2)

    # BCE: only pid==0 computes and stores the mean loss
    if pid == 0:
        acc = tl.zeros((BCE_BLK,), dtype=logits_ptr.dtype.element_ty)
        for i in range(0, N_bce, BCE_BLK):
            offs = i + tl.arange(0, BCE_BLK)
            mk = offs < N_bce
            x = tl.load(logits_ptr + offs, mask=mk, other=0.0)
            t = tl.load(targets_ptr + offs, mask=mk, other=0.0)
            ax = tl.abs(x)
            ev = tl.maximum(x, 0.0) - x * t + tl.log(1.0 + tl.exp(-ax))
            ev = tl.where(mk, ev, 0.0)
            acc += ev
        total = tl.sum(acc)
        mean_loss = total / N_bce
        tl.store(loss_out_ptr, mean_loss)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        B = logits.shape[0]
        K = self.num_features
        N_bce = logits.numel()
        dev = logits.device
        dt = logits.dtype

        BM, BN = 16, 32
        NUM_MT = triton.cdiv(B, BM)
        NUM_NT = triton.cdiv(K, BN)
        TOTAL_PROGS = NUM_MT * NUM_NT

        glu_out = torch.empty((B, K), device=dev, dtype=input_glu.dtype)
        loss_out = torch.empty((), device=dev, dtype=dt)

        _fused_bce_glu_single_launch[(TOTAL_PROGS,)](
            logits, targets, input_glu,
            loss_out, glu_out,
            N_bce, B, K,
            NUM_MT, NUM_NT,
            BM=BM, BN=BN,
            BCE_BLK=128,
        )

        return loss_out, glu_out
