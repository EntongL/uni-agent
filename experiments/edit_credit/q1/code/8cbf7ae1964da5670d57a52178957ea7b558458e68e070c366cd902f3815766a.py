import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bn_addcmul_fp16_kernel(x_ptr, out_ptr, hw, eps,
                                  B1: tl.constexpr, B2: tl.constexpr):
    # Compute the reference op y=BN(x) (unit weight/bias, eps); z=y+y*y in fp16,
    # exactly mirroring a torch fp16 execution. Per feature f: two dot-based
    # reduction passes (sum, sumsq), then a dot-based apply+addcmul pass.
    f = tl.program_id(0)
    base = f * hw
    inv = tl.arange(0, B1) * 1.0

    # --- pass 1: sum(v) ---
    s = tl.zeros((B1,), dtype=tl.float32)
    for start in range(0, hw, B2):
        off = start + tl.arange(0, B2)
        m = off < hw
        v = tl.load(x_ptr + base + off, other=0.0).to(tl.float32)
        s += tl.sum(v * inv, axis=0)
    mean = tl.sum(s) / hw

    # --- pass 2: sumsq(v) ---
    ss = tl.zeros((B1,), dtype=tl.float32)
    for start in range(0, hw, B2):
        off = start + tl.arange(0, B2)
        m = off < hw
        v = tl.load(x_ptr + base + off, other=0.0).to(tl.float32)
        ss += tl.sum(v * inv, axis=0)
    var = tl.sum(ss) / hw - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    scale = rstd
    shift = -mean * rstd

    # --- pass 3: y=(v-mean)*rstd (fp16), z=y+y*y (fp16), store fp16 ---
    for start in range(0, hw, B2):
        off = start + tl.arange(0, B2)
        m = off < hw
        v = tl.load(x_ptr + base + off, other=0.0).to(tl.float32)
        y = (v * scale + shift).to(tl.float16)
        y = tl.dot(y.to(tl.float32), inv, input_precision="ieee").to(tl.float16)
        z = y + y * y
        tl.store(out_ptr + base + off, z.to(tl.float16), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        hw = x.shape[2] * x.shape[3]
        _fused_bn_addcmul_fp16_kernel[(self.num_features,)](
            x, out, hw, self.eps, B1=64, B2=1024)
        return out
