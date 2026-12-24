import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: roll along (N,H,W) with a fixed circular shift (no data-dependent
# control flow) and write the rolled values back into the SAME contiguous
# buffer in-place so the downstream kernels can reuse the one tensor.
#   x'[(n+h)%N, (w+h)%W, c, d, (t+t)%T] = x[n, w, c, d, t]
# ---------------------------------------------------------------------------
@triton.jit
def _roll_3d(x, N, W, T, s, n_stride, h_stride, w_stride, c_stride, d_stride):
    n = tl.program_id(0)
    w = tl.program_id(1)
    c = tl.program_id(2)
    d = tl.program_id(3)

    nsrc = (n + s) % N
    wsrc = (w + s) % W
    tsrc = tl.arange(0, T)

    src_off = nsrc * n_stride + wsrc * w_stride + c * c_stride + d * d_stride + tsrc
    dst_off = n * n_stride + w * w_stride + c * c_stride + d * d_stride + tsrc

    v = tl.load(x + src_off)
    tl.store(x + dst_off, v)


# ---------------------------------------------------------------------------
# Kernel 2: running mean / variance over all spatial positions per channel.
#   grid = (C,); each program scans every element once (batch/channel fixed).
# ---------------------------------------------------------------------------
@triton.jit
def _bn_stats(x, msum, vsum, H, W, T,
              n_stride, h_stride, w_stride, c_stride, d_stride, BLK):
    c = tl.program_id(0)
    ntot = H * W * T
    cbase = c * c_stride
    ssum = 0.0
    sqsum = 0.0
    offs = tl.arange(0, BLK)
    for i in range(0, ntot, BLK):
        k = i + offs
        off = cbase + (k // (W * T)) * n_stride \
                    + ((k // T) % W) * w_stride \
                    + (k % T) * d_stride
        v = tl.load(x + off)
        ssum += tl.sum(v)
        sqsum += tl.sum(v * v)
    msum[c] = ssum
    vsum[c] = sqsum - (ssum * ssum) / ntot


# ---------------------------------------------------------------------------
# Kernel 3: normalise the whole tensor with per-channel running mean/var.
#   grid = (C,); each program scans every element once.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_norm(x, msum, vsum, weight, bias, eps, H, W, T,
             n_stride, h_stride, w_stride, c_stride, d_stride, BLK):
    c = tl.program_id(0)
    ntot = H * W * T
    cbase = c * c_stride

    ssum = tl.load(msum + c)
    vsum = tl.load(vsum + c)
    mean = ssum / ntot
    var = vsum / ntot
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + c)
    biasv = tl.load(bias + c)

    offs = tl.arange(0, BLK)
    for i in range(0, ntot, BLK):
        k = i + offs
        off = cbase + (k // (W * T)) * n_stride \
                    + ((k // T) % W) * w_stride \
                    + (k % T) * d_stride
        v = tl.load(x + off)
        o = (v - mean) * rstd * w + biasv
        tl.store(x + off, o)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.eps = 1e-5
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_parameter("weight", nn.Parameter(torch.ones(num_features)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(num_features)))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W, T = x.shape
        s = self.roll_amount
        dev = x.device
        f32 = x.dtype
        ntot = H * W * T

        xflat = x.view(-1)
        # flat contiguous strides (x' layout: [N, H, W, C, D], c=d, h=w, d=t)
        n_stride = H * W * T
        w_stride = W * T
        c_stride = T
        d_stride = 1

        # 1) roll in-place (single contiguous buffer reused end-to-end)
        _roll_3d[(N, W, C, 1)](xflat, N, W, T, s,
                               n_stride, w_stride, w_stride, c_stride, d_stride)

        # 2) running mean / variance per channel
        msum = torch.empty(C, device=dev, dtype=f32)
        vsum = torch.empty(C, device=dev, dtype=f32)
        _bn_stats[(C, 1)](xflat, msum, vsum, H, W, T,
                          n_stride, w_stride, w_stride, c_stride, d_stride, T)

        # 3) normalise in-place with the running stats
        _bn_norm[(C, 1)](xflat, msum, vsum, self.weight, self.bias, self.eps,
                         H, W, T, n_stride, w_stride, w_stride, c_stride, d_stride, T)

        return x.view(N, C, H, W, T)
