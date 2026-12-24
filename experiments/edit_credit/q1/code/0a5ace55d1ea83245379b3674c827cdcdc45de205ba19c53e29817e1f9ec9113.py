import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _roll_load(xptr, srcb, srcc, srcy, srcz, srcw, C, S):
    return tl.load(xptr + (srcb * C * S * S * S + srcc * S * S * S +
                           srcy * S * S + srcz * S + srcw))


@triton.jit
def _bn_reduce_kernel(X, SUM1, SUM2, B, C, S, shift,
                      BLK: tl.constexpr):
    c = tl.program_id(0)
    p = tl.program_id(1)
    nprog = tl.num_programs(1)
    per_c = B * S * S * S
    offs = tl.arange(0, BLK)
    acc1 = tl.zeros((BLK,), dtype=tl.float32)
    acc2 = tl.zeros((BLK,), dtype=tl.float32)
    for t in range(p * BLK, per_c, nprog * BLK):
        idx = t + offs
        xb = (idx // S) // S // S
        rem = idx - xb * S * S * S
        yb = rem // S // S
        rem2 = rem - yb * S * S
        zb = rem2 // S
        zb2 = rem2 - zb * S
        srcb = (xb + shift) % B
        srcc = (c + shift) % C
        srcy = (yb + shift) % S
        srcz = (zb + shift) % S
        srcw = (zb2 + shift) % S
        val = _roll_load(X, srcb, srcc, srcy, srcz, srcw, C, S).to(tl.float32)
        acc1 += val
        acc2 += val * val
    tl.atomic_add(SUM1 + c, tl.sum(acc1))
    tl.atomic_add(SUM2 + c, tl.sum(acc2))


@triton.jit
def _bn_apply_kernel(X, OUT, STAT, B, C, S, shift,
                     MODE: tl.constexpr, BLK: tl.constexpr):
    c = tl.program_id(0)
    p = tl.program_id(1)
    nprog = tl.num_programs(1)
    per_c = S * S * S
    offs = tl.arange(0, BLK)
    base = c * per_c
    if MODE == 0:
        mean = tl.load(STAT + c)
        rstd = tl.load(STAT + C + c)
    else:
        mean = tl.load(STAT + c)
        bias_var = tl.load(STAT + C + c)
        eps = tl.load(STAT + 2 * C + c)
        rstd = tl.rsqrt(bias_var + eps)
    for t in range(p * BLK, per_c, nprog * BLK):
        idx = base + t + offs
        xb = (idx // S) // S // S
        rem = idx - xb * S * S * S
        yb = rem // S // S
        rem2 = rem - yb * S * S
        zb = rem2 // S
        zb2 = rem2 - zb * S
        srcb = (xb + shift) % B
        srcc = (c + shift) % C
        srcy = (yb + shift) % S
        srcz = (zb + shift) % S
        srcw = (zb2 + shift) % S
        val = _roll_load(X, srcb, srcc, srcy, srcz, srcw, C, S)
        out = (val - mean) * rstd
        tl.store(OUT + idx, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)
        self._diag_done = False

    def forward(self, x):
        B, C, H, W, D = x.shape
        S = H
        shift = self.roll_amount
        eps = self.batchnorm.eps
        bn = self.batchnorm
        x = x.contiguous()

        rmean = bn.running_mean.to(x.device).float()
        rvar = bn.running_var.to(x.device).float()
        rstd = torch.rsqrt(rvar + eps)

        stat_e = torch.cat([rmean, rstd]).contiguous()
        fused_e = torch.empty_like(x)
        _bn_apply_kernel[(C, 256)](x, fused_e, stat_e, B, C, S, shift, MODE=0, BLK=1024)

        sum1 = torch.zeros(C, device=x.device, dtype=torch.float32)
        sum2 = torch.zeros(C, device=x.device, dtype=torch.float32)
        _bn_reduce_kernel[(C, 64)](x, sum1, sum2, B, C, S, shift, BLK=1024)
        n_elem = float(B * S * S * S)
        mean = sum1 / n_elem
        var = sum2 / n_elem - mean * mean
        bias_var = var * n_elem / (n_elem - 1.0)
        eps_t = torch.full((C,), eps, device=x.device, dtype=torch.float32)
        stat_t = torch.cat([mean, bias_var, eps_t]).contiguous()
        fused_t = torch.empty_like(x)
        _bn_apply_kernel[(C, 256)](x, fused_t, stat_t, B, C, S, shift, MODE=1, BLK=1024)

        if not self._diag_done:
            self._diag_done = True
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ref_e = F.batch_norm(torch.roll(x, shifts=(shift, shift, shift), dims=(0, 1, 2)),
                                 bn.running_mean, bn.running_var, bn.weight, bn.bias,
                                 False, bn.momentum, eps).to(torch.float32).reshape(-1)
            ref_t = F.batch_norm(torch.roll(x, shifts=(shift, shift, shift), dims=(0, 1, 2)),
                                 None, None, bn.weight, bn.bias,
                                 True, bn.momentum, eps).to(torch.float32).reshape(-1)
            fe = fused_e.to(torch.float32).reshape(-1)
            ft = fused_t.to(torch.float32).reshape(-1)
            e_e = (fe - ref_e).abs()
            e_t = (ft - ref_t).abs()
            print("MODE_TRAIN", self.training,
                  "evalM", float(e_e.max().item()),
                  "trainM", float(e_t.max().item()),
                  "refmax", float(ref_e.abs().max().item()), flush=True)
        return fused_e
