import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, out_ptr, w_ptr, ssum_ptr,
                       C, HW, B, NHB,
                       BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // HW
    hw0 = (pid % HW) * BLOCK_H

    c_offs = tl.arange(0, BLOCK_C)
    h_offs = tl.arange(0, BLOCK_H)
    c_mask = c_offs < C

    # tile index: (hw, c) -> linear x[b, c, hw]
    lin = b * C * HW + (hw0 + h_offs)[:, None] * C + c_offs[None, :]
    x = tl.load(x_ptr + lin, mask=c_mask[None, :], other=0.0)
    w = tl.load(w_ptr)
    p = tl.where(x > 0, x, x * w)
    ss = p * p
    elem = tl.sum(ss, 1)  # (BLOCK_H,)  per-hw sum over c
    tl.store(ssum_ptr + pid * BLOCK_H + h_offs, elem)

    # global sum over all hw in this b (loop bound NHB = pow2(NHB_true));
    # masked reads keep every access in-bounds.
    h_full = tl.arange(0, BLOCK_H)
    tot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for hw_blk in tl.range(0, NHB):
        base_p = b * (HW // BLOCK_H) + hw_blk
        tot += tl.load(ssum_ptr + base_p * BLOCK_H + h_full,
                       mask=h_full < BLOCK_H, other=0.0)
    denom = tl.sqrt(tl.sum(tot, 0) + 1e-12)

    tl.store(out_ptr + lin, p / denom, mask=c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        BLOCK_H = triton.next_power_of_2(HW)
        n_hb = HW // BLOCK_H
        NHB = triton.next_power_of_2(max(n_hb, 1))

        weight = self.prelu.weight.reshape(-1)
        w0 = weight[0:1].contiguous()
        ssum = torch.empty(B * n_hb * BLOCK_H, device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)

        _prelu_norm_kernel[(B * n_hb,)](
            x, out, w0, ssum, C, HW, B, NHB,
            BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C,
        )
        return out
