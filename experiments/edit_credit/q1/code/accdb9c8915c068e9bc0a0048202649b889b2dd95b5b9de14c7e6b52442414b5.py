import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_var_kernel(X, mean_ptr, var_ptr, C, M,
                     BLOCK_M: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * C + c) * M
    offs = tl.arange(0, BLOCK_M)
    s = tl.zeros((BLOCK_M,), tl.float32)
    ss = tl.zeros((BLOCK_M,), tl.float32)
    for start in range(0, M, BLOCK_M):
        cur = start + offs
        x = tl.load(X + base + cur, mask=cur < M, other=0.0)
        s += x
        ss += x * x
    mean = tl.sum(s, axis=0) / M
    var = tl.sum(ss, axis=0) / M - mean * mean
    tl.store(mean_ptr + b * C + c, mean)
    tl.store(var_ptr + b * C + c, var)


@triton.jit
def _norm_logsum_kernel(X, LOGSUM, C, M, mean_ptr, var_ptr,
                        eps, weight_ptr, bias_ptr,
                        BLOCK_M: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)

    mean = tl.load(mean_ptr + b * C + c)
    var = tl.load(var_ptr + b * C + c)
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    beta = tl.load(bias_ptr + c)

    base = (b * C + c) * M
    offs = tl.arange(0, BLOCK_M)
    lse = tl.full((), -float("inf"), tl.float32)
    for start in range(0, M, BLOCK_M):
        cur = start + offs
        mask = cur < M
        x = tl.load(X + base + cur, mask=mask, other=0.0)
        y = (x - mean) * inv * w + beta
        ly = tl.where(mask, tl.log(y), -float("inf"))
        m_new = tl.maximum(lse, tl.max(ly, axis=0))
        lse = m_new + tl.log(tl.exp(lse - m_new) + tl.sum(tl.exp(ly - m_new), axis=0))

    tl.store(LOGSUM + b * C + c, lse)


@triton.jit
def _exp_kernel(LOGSUM, OUT, C, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    lse = tl.load(LOGSUM + i)
    val = tl.exp(lse)
    tl.store(OUT + i, val)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        M = H * W
        x2d = x.reshape(B, C, M)
        dev = x.device

        eps = float(self.batchnorm2d.eps)
        if self.batchnorm2d.affine:
            w = self.batchnorm2d.weight
            beta = self.batchnorm2d.bias
        else:
            w = torch.ones(C, dtype=x.dtype, device=dev)
            beta = torch.zeros(C, dtype=x.dtype, device=dev)

        mean = torch.empty(B, C, dtype=torch.float32, device=dev)
        var = torch.empty(B, C, dtype=torch.float32, device=dev)
        logsum = torch.empty(B, C, dtype=torch.float32, device=dev)
        out = torch.empty(B, C, 1, dtype=x.dtype, device=dev)

        BLOCK_M = 1024
        _mean_var_kernel[(B, C)](x2d, mean, var, C, M, BLOCK_M=BLOCK_M)
        _norm_logsum_kernel[(B, C)](x2d, logsum, C, M, mean, var, eps, w, beta,
                                    BLOCK_M=BLOCK_M)
        _exp_kernel[(B * C,)](logsum, out, C, BLOCK=1)

        return out


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [3]
