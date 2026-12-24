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
                eps, N,
                BLOCK: tl.constexpr):
    # 1D grid; each program loops over tiles of the flat output (contiguous writes,
    # gathered reads because roll permutes the source).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for start in tl.range(pid * BLOCK, N, npg * BLOCK):
        o = start + offs
        m = o < N
        # decode flat output index -> (b,c,h,w,d)
        d = o % D
        o1 = o // D
        w = o1 % W
        o2 = o1 // W
        h = o2 % H
        o3 = o2 // H
        c = o3 % C
        b = o3 // C

        sb = (b - shiftB) % B
        sh = (h - shiftH) % H
        sw = (w - shiftW) % W
        # source flat index for X[sb,c,sh,sw,d]
        src = ((sb * C + c) * H + sh) * W * D + sw * D + d

        x = tl.load(X + src, mask=m, other=0.0)
        bc = b * C + c
        mean = tl.load(Mean + bc, mask=m, other=0.0)
        var = tl.load(Var + bc, mask=m, other=0.0)
        wt = tl.load(Wt + c, mask=m, other=0.0)
        bs = tl.load(Bs + c, mask=m, other=0.0)
        y = (x - mean) / tl.sqrt(var + eps) * wt + bs
        tl.store(Y + o, y, mask=m)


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
        N = B * C * H * W * D
        mean = torch.empty(B * C, device=dev, dtype=torch.float32)
        var = torch.empty(B * C, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)

        HW = H * W * D
        BM = 128
        _meanvar_linear[(B, C)](x, mean, var, HW, BLOCK=BM)

        BLOCK = 1024
        GRID = 4096
        _roll_apply[(GRID,)](
            x, y, mean, var,
            self.batchnorm.weight, self.batchnorm.bias,
            B, C, H, W, D, sb, sh, sw, eps, N,
            BLOCK=BLOCK)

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
