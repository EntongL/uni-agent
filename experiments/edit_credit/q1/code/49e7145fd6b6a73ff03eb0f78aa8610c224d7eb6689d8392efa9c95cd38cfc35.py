import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meanvar_linear(X, Mean, Var,
                    HW,
                    BLOCK: tl.constexpr):
    # one program per (b, c). X is contiguous [B,C,H,W,D]; each (b,c) slice is HW contiguous.
    b = tl.program_id(0)
    c = tl.program_id(1)
    C = tl.num_programs(1)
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
                eps,
                BLOCK_D: tl.constexpr):
    # 3D grid: (b*C + c, h*W + w, d-block)
    # Y[b,c,h,w,d] = f( X[(b-shiftB)%B, c, (h-shiftH)%H, (w-shiftW)%W, d] )
    bc = tl.program_id(0)
    hw = tl.program_id(1)
    db = tl.program_id(2)

    b = bc // C
    c = bc - b * C
    h = hw // W
    w = hw - h * W

    sb = (b - shiftB) % B
    sh = (h - shiftH) % H
    sw = (w - shiftW) % W

    doffs = db * BLOCK_D + tl.arange(0, BLOCK_D)
    dm = doffs < D

    # source flat index for X[sb,c,sh,sw,d]
    src_base = ((sb * C + c) * H + sh) * W * D + sw * D
    # dest flat index for Y[b,c,h,w,d]
    dst_base = ((b * C + c) * H + h) * W * D + w * D

    x = tl.load(X + src_base + doffs, mask=dm, other=0.0)
    mean = tl.load(Mean + (b * C + c))
    var = tl.load(Var + (b * C + c))
    wt = tl.load(Wt + c)
    bs = tl.load(Bs + c)
    y = (x - mean) / tl.sqrt(var + eps) * wt + bs
    tl.store(Y + dst_base + doffs, y, mask=dm)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.batchnorm = nn.BatchNorm3d(num_features)
        # keep affine params at defaults (weight=1, bias=0) to match the fresh reference module
        with torch.no_grad():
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

        eps = self.batchnorm.eps
        mean = torch.empty(B * C, device=dev, dtype=torch.float32)
        var = torch.empty(B * C, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)

        HW = H * W * D
        BM = 128
        _meanvar_linear[(B, C)](x, mean, var, HW, BLOCK=BM)

        BLOCK_D = 32
        n_db = (D + BLOCK_D - 1) // BLOCK_D
        _roll_apply[(B * C, H * W, n_db)](
            x, y, mean, var,
            self.batchnorm.weight, self.batchnorm.bias,
            B, C, H, W, D, sb, sh, sw, eps,
            BLOCK_D=BLOCK_D)

        return y


if __name__ == "__main__":
    num_features = 64
    shift_amount = 1
    m = ModelNew(num_features, shift_amount)
    x = torch.randn(128, num_features, 32, 32, 32)
    out = m(x)
    ref = torch.nn.BatchNorm3d(num_features)  # training mode, fresh
    r = torch.roll(x, shifts=(shift_amount, shift_amount, shift_amount), dims=(0, 1, 2))
    r = ref(r)
    print("max diff", (out - r).abs().max().item())
    print("shape", out.shape)
