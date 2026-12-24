import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_stats_kernel(x_ptr, mean_ptr, rvar_ptr, num_steps, T, C,
                       BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_SIZE)
    offs_m = tl.arange(0, num_steps)
    off2 = offs_m[:, None] * C + c[None, :] + offs_s[None, :]
    mask = offs_s[None, :] < T
    val = tl.load(x_ptr + off2, mask=mask, other=0.0).to(tl.float64)
    acc_sum = tl.sum(val, 1)
    acc_sq = tl.sum(val * val, 1)
    S = tl.sum(acc_sum)
    Q = tl.sum(acc_sq)
    CT = C.to(tl.float64) * T.to(tl.float64)
    mu = S / CT
    var = Q / CT - mu * mu
    rvar = var * CT / (CT - 1.0)
    tl.store(mean_ptr + c, mu.to(mean_ptr.dtype.element_ty))
    tl.store(rvar_ptr + c, rvar.to(rvar_ptr.dtype.element_ty))


@triton.jit
def _bn1d_apply_kernel(x_ptr, mean_ptr, rvar_ptr, w_ptr, b_ptr, o_ptr,
                       T, C, eps,
                       BLOCK_SIZE: tl.constexpr, AFF: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // T
    m = pid % T
    off2 = m * C + c + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < T
    val = tl.load(x_ptr + off2, mask=mask)
    mu = tl.load(mean_ptr + c).to(tl.float32)
    rv = tl.load(rvar_ptr + c).to(tl.float32)
    sd = tl.sqrt(rv + eps)
    z = (val - mu) / sd
    if AFF:
        wv = tl.load(w_ptr + c)
        bv = tl.load(b_ptr + c)
        z = z * wv + bv
    tl.store(o_ptr + off2, z.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _stack_copy_kernel(s0_ptr, dst_ptr, BCT, BLK: tl.constexpr):
    pid = tl.program_id(0)
    off2 = pid * BLK + tl.arange(0, BLK)
    mask = off2 < BCT
    v = tl.load(s0_ptr + off2, mask=mask)
    tl.store(dst_ptr + off2, v, mask=mask)
    tl.store(dst_ptr + BCT + off2, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum,
                                affine=affine, track_running_stats=track_running_stats)
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.training = False
        B, C, T = x.shape
        x = x.contiguous()
        xp = x.float()
        dev = x.device
        dtype = x.dtype

        mean_b = torch.empty((C,), device=dev, dtype=dtype)
        rvar_b = torch.empty((C,), device=dev, dtype=dtype)
        y = torch.empty((B, C, T), device=dev, dtype=dtype)

        BLOCK = 128
        num_steps = triton.cdiv(T, BLOCK)
        _bn1d_stats_kernel[(C,)](xp, mean_b, rvar_b, num_steps, T, C, BLOCK_SIZE=BLOCK)

        AFF = bool(self.affine)
        w = self.bn.weight if AFF else xp
        b = self.bn.bias if AFF else xp
        _bn1d_apply_kernel[(B * C,)](xp, mean_b, rvar_b, w, b, y,
                                     T, C, float(self.eps),
                                     BLOCK_SIZE=BLOCK, AFF=AFF)

        if self.track_running_stats:
            m = float(self.momentum)
            self.bn.running_mean.copy_((1.0 - m) * self.bn.running_mean + m * mean_b.to(dtype))
            self.bn.running_var.copy_((1.0 - m) * self.bn.running_var + m * rvar_b.to(dtype))

        out = torch.empty((2, B, C, T), device=dev, dtype=dtype)
        BCT = B * C * T
        SB = 256
        _stack_copy_kernel[(triton.cdiv(BCT, SB),)](y, out, BCT, BLK=SB)
        return out


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
