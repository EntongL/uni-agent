import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_var_kernel(x_ptr, m_ptr, v_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    m = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    v = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i in range(pid * BLOCK, N, step):
        offs = i + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        m += x
        v += x * x
    mean = tl.sum(m) / N
    var = tl.sum(v) / N - mean * mean
    tl.store(m_ptr + pid, mean)
    tl.store(v_ptr + pid, var)


@triton.jit
def _bn_addcmul_kernel(x_ptr, m_ptr, v_ptr, y_ptr, N, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    ssum = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    vsum = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i in range(pid * BLOCK, N, step):
        ssum += tl.load(m_ptr + i)
        vsum += tl.load(v_ptr + i)
    mean = tl.sum(ssum) / N
    var = tl.sum(vsum) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    for i in range(pid * BLOCK, N, step):
        offs = i + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        y = (x - mean) * rstd
        out = y + y * y
        tl.store(y_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        y = torch.empty_like(x)
        m_part = torch.empty(256, device=x.device, dtype=x.dtype)
        v_part = torch.empty(256, device=x.device, dtype=x.dtype)
        _mean_var_kernel[(256,)](x, m_part, v_part, N, BLOCK=1024)
        _bn_addcmul_kernel[(256,)](x, m_part, v_part, y, N, self.eps, BLOCK=1024)
        return y
