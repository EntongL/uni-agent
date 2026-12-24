import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_partial_stats(X_ptr, part_ptr,
                      N, C, HW, chunk_n,
                      HW_BLOCK: tl.constexpr):
    # program_id(0) -> c, program_id(1) -> nchunk j
    c = tl.program_id(0)
    j = tl.program_id(1)
    n0 = j * chunk_n
    n1 = tl.minimum(n0 + chunk_n, N)
    CHW = C * HW
    svec = tl.zeros((HW_BLOCK,), dtype=tl.float32)
    qvec = tl.zeros((HW_BLOCK,), dtype=tl.float32)
    for n in range(n0, n1):
        base = n * CHW + c * HW
        for hb in range(0, HW, HW_BLOCK):
            offs = hb + tl.arange(0, HW_BLOCK)
            m = offs < HW
            v = tl.load(X_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            svec += v
            qvec += v * v
    ssum = tl.sum(svec, 0)
    qsum = tl.sum(qvec, 0)
    pbase = (c * tl.num_programs(1) + j) * 2
    tl.store(part_ptr + pbase + 0, ssum)
    tl.store(part_ptr + pbase + 1, qsum)


@triton.jit
def _bn_reduce(part_ptr, mean_ptr, rstd_ptr,
               C, SPLITN, chunk_n, N, HW, eps):
    c = tl.program_id(0)
    total_sum = 0.0
    total_sq = 0.0
    total_cnt = 0.0
    for j in range(SPLITN):
        n0 = j * chunk_n
        n1 = tl.minimum(n0 + chunk_n, N)
        cnt = (n1 - n0).to(tl.float32) * HW
        pbase = (c * SPLITN + j) * 2
        ps = tl.load(part_ptr + pbase + 0)
        pq = tl.load(part_ptr + pbase + 1)
        total_sum += ps
        total_sq += pq
        total_cnt += cnt
    mean = total_sum / total_cnt
    var = total_sq / total_cnt - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply(X_ptr, W_ptr, B_ptr, mean_ptr, rstd_ptr, Y_ptr,
              C, HW, alpha,
              CHW, TOTAL,
              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < TOTAL
    rem = offs % CHW
    c = rem // HW
    x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + c, mask=m, other=0.0)
    rstd = tl.load(rstd_ptr + c, mask=m, other=1.0)
    gam = tl.load(W_ptr + c, mask=m, other=1.0)
    bet = tl.load(B_ptr + c, mask=m, other=0.0)
    y = (x - mean) * rstd * gam + bet
    y = tl.minimum(tl.maximum(y, -alpha), alpha)
    tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.alpha = alpha
        self.register_buffer("bn_weight", torch.ones(num_features))
        self.register_buffer("bn_bias", torch.zeros(num_features))
        self.register_buffer("bn_running_mean", torch.zeros(num_features))
        self.register_buffer("bn_running_var", torch.ones(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        CHW = C * HW
        TOTAL = N * C * HW
        dev = x.device
        f32 = torch.float32

        w = self.bn_weight if self.bn_weight.device == dev else self.bn_weight.to(dev)
        b = self.bn_bias if self.bn_bias.device == dev else self.bn_bias.to(dev)

        SPLITN = 16
        chunk_n = triton.cdiv(N, SPLITN)
        SPLITN = triton.cdiv(N, chunk_n)

        part = torch.empty((C, SPLITN, 2), device=dev, dtype=f32)
        HW_BLOCK = 1024
        _bn_partial_stats[(C, SPLITN)](
            x, part, N, C, HW, chunk_n,
            HW_BLOCK=HW_BLOCK,
        )

        mean = torch.empty((C,), device=dev, dtype=f32)
        rstd = torch.empty((C,), device=dev, dtype=f32)
        _bn_reduce[(C,)](
            part, mean, rstd, C, SPLITN, chunk_n, N, HW, self.eps,
        )

        y = torch.empty((N, C, H, W), device=dev, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)
        _bn_apply[grid](
            x, w, b, mean, rstd, y,
            C, HW, self.alpha, CHW, TOTAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y


def get_inputs():
    batch_size = 64
    num_channels = 3
    height = 128
    width = 128
    x = torch.randn(batch_size, num_channels, height, width)
    return [x]


def get_init_inputs():
    return [3, 1e-5, 0.1, 0.5]
