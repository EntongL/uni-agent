import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _bn_kernel(xp, gp, bp, mp, ip, op, B, C, H, W, D, sh, eps, BD: tl.constexpr, BHW: tl.constexpr):
    b = tl.program_id(0); c = tl.program_id(1)
    s0 = (b - sh) % B; s1 = (b + sh) % H; s2 = (b + sh) % W
    m = tl.zeros((BD,), dtype=tl.float32); ss = tl.zeros((BD,), dtype=tl.float32)
    for i in range(0, BHW):
        v = tl.load(xp + i + b * C * H * W * D + c * H * W * D + tl.arange(0, BD))
        m += v; ss += v * v
    m = tl.reduce(m, 0, tl.maximum); ss = tl.reduce(ss, 0, tl.maximum)
    n = BHW * BD; inv = 1.0 / n
    mean = m * inv; var = ss * inv - mean * mean; var = tl.where(var < 0.0, 0.0, var)
    invstd = tl.rsqrt(var + eps)
    a = tl.load(gp + c) * invstd; bpar = tl.load(bp + c) - mean * a
    out_base = b * C * H * W * D + c * H * W * D + s1 * W * D + s2 * D
    for i in range(0, BHW):
        v = tl.load(xp + i + s0 * C * H * W * D + c * H * W * D + tl.arange(0, BD))
        tl.store(op + i + out_base + tl.arange(0, BD), a * v + bpar)
class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self._gamma = nn.Parameter(torch.ones(num_features))
        self._beta = nn.Parameter(torch.zeros(num_features))
        self._eps = 1e-5
    def forward(self, x):
        B, C, H, W, D = x.shape
        x = x.contiguous()
        out = x
        BD = 32
        _bn_kernel[(B, C)](x, self._gamma, self._beta, None, None, out, B, C, H, W, D, int(self.roll_amount), self._eps, BD=BD, BHW=H * W * D)
        return out
