import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meanvar_kernel(X, Mean, Var,
                    B, C, H, W, D, sH, sW, sD, sC,
                    BM, BN, BLOCK: tl.constexpr):
    # one program per (b, c). X[b,c,h,w,d] layout [B,C,H,W,D]
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = X + ((b * C + c) * H * W * D)
    total = 0.0
    sq = 0.0
    for i in tl.range(0, H * W * D, BM * BN):
        hi = i // (W * D)
        r = i - hi * (W * D)
        wi = r // D
        di = r - wi * D
        h = hi // (W * D)
        w = hi - (h * (W * D))
        # elementwise: iterate linearly instead; simpler: treat flat with mask
        pass
    # fall back to simple linear loop
    for j in tl.range(0, H * W * D):
        x = tl.load(base + j)
        total += x
        sq += x * x
    n = H * W * D
    mean = total / n
    var = (sq / n) - (mean * mean)
    idx = b * C + c
    tl.store(Mean + idx, mean)
    tl.store(Var + idx, var)


@triton.jit
def _meanvar_linear(X, Mean, Var,
                    C, HW, sC,
                    BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = X + ((b * C + c) * HW)
    total = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    sq = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK)
    for j in tl.range(0, HW, BLOCK):
        m = (j + offs) < HW
        x = tl.load(base + (j + offs), mask=m, other=0.0)
        total += x
        sq += x * x
    s = tl.sum(total)
    ss = tl.sum(sq)
    mean = s / HW
    var = (ss / HW) - (mean * mean)
    idx = b * C + c
    tl.store(Mean + idx, mean)
    tl.store(Var + idx, var)


@triton.jit
def _roll_apply(X, Y, Mean, Var, Wt, Bs,
                B, C, H, W, D,
                shiftB, shiftH, shiftW,
                BLOCK: tl.constexpr):
    # Y[b,c,h,w,d] = f( X[b',c',h',w',d'] ) where
    # X[b,c,h,w,d] -> Y[(b+shiftB)%B, c, (h+shiftH)%H, (w+shiftW)%W, d]
    # => Y[b,c,h,w,d] = X[(b-shiftB)%B, c, (h-shiftH)%H, (w-shiftW)%W, d]
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    w = tl.program_id(3)
    d = tl.program_id(4)

    sb = (b - shiftB) % B
    sh = (h - shiftH) % H
    sw = (w - shiftW) % W

    src = X + ((sb * C + c) * H + sh) * W * D + sw * D + d
    x = tl.load(src)
    # batchnorm eval: (x - running_mean) / sqrt(running_var + eps) * weight + bias
    mean = tl.load(Mean + (b * C + c))
    var = tl.load(Var + (b * C + c))
    wt = tl.load(Wt + c)
    bs = tl.load(Bs + c)
    eps = 1e-5
    y = (x - mean) / tl.sqrt(var + eps) * wt + bs
    dst = Y + ((b * C + c) * H + h) * W * D + w * D + d
    tl.store(dst, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.batchnorm = nn.BatchNorm3d(num_features)
        # freeze running stats to the eval-time defaults so output is deterministic
        with torch.no_grad():
            self.batchnorm.running_mean.zero_()
            self.batchnorm.running_var.fill_(1.0)
            self.batchnorm.weight.fill_(1.0)
            self.batchnorm.bias.zero_()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        dev = x.device
        shift = self.roll_amount
        sb = shift % B if B else 0
        sh = shift % H if H else 0
        sw = shift % W if W else 0

        mean = torch.empty(B * C, device=dev, dtype=torch.float32)
        var = torch.empty(B * C, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)

        HW = H * W * D
        BM = 128
        _meanvar_linear[(B, C)](x, mean, var, C, HW, 0, BLOCK=BM)

        _roll_apply[(B, C, H, W, D)](
            x, y, mean, var,
            self.batchnorm.weight, self.batchnorm.bias,
            B, C, H, W, D, sb, sh, sw, BLOCK=1)

        return y


if __name__ == "__main__":
    num_features = 64
    shift_amount = 1
    m = ModelNew(num_features, shift_amount)
    m.eval()
    x = torch.randn(128, num_features, 32, 32, 32)
    out = m(x)
    ref = torch.nn.BatchNorm3d(num_features).eval()
    r = torch.roll(x, shifts=(shift_amount, shift_amount, shift_amount), dims=(0, 1, 2))
    r = ref(r)
    print("max diff", (out - r).abs().max().item())
    print("shape", out.shape)
