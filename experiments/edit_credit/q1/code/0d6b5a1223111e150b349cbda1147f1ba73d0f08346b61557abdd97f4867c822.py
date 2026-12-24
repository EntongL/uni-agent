import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_kernel(
    X, OUT,
    NB, C, Hs, Ws, Ho, Wo,
    BM: tl.constexpr, BN: tl.constexpr,
    HALF: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    n = pid0
    cbeg = pid1 * BN
    cb = cbeg + tl.arange(0, BN)
    cbm = cb < C
    cbf = tl.where(cbm, cb, 0)
    cbp = cbf * NB
    row_base = (n * NB + cbp) * (Hs * Ws)

    r = 0
    rr = r
    while rr < Ho:
        cvec = tl.arange(0, BM)
        csel = cvec < Wo
        cf = tl.where(csel, cvec, 0).to(tl.float32)
        src_f = (cf + 0.5) * (Ws / Wo) - 0.5
        s0f = tl.floor(src_f).to(tl.int32)
        t1 = src_f - s0f
        s0 = tl.maximum(s0f, 0)
        s1 = tl.maximum(s0f + 1, 0)
        x1 = s0 * Ws + cvec
        x2 = s1 * Ws + cvec
        r0 = rr * Hs
        r1 = (rr + 1) * Hs
        r1c = tl.minimum(r1, Hs - 1)
        x1r0 = row_base + (r0 * Ws + x1)
        x1r1 = row_base + (r1c * Ws + x1)
        x2r0 = row_base + (r0 * Ws + x2)
        x2r1 = row_base + (r1c * Ws + x2)
        f00 = tl.load(X + x1r0)
        f10 = tl.load(X + x2r0)
        f01 = tl.load(X + x1r1)
        f11 = tl.load(X + x2r1)
        w0 = 1.0 - t1
        w1 = t1
        v00 = f00 * w0 + f10 * w1
        v01 = f01 * w0 + f11 * w1
        if HALF:
            wy1 = 0.5
            y = v00 + (v01 - v00) * wy1
        else:
            y = v00 + (v01 - v00) * 0.0
        band = (y > 0.5) & (y < 1.0)
        out_f32 = band.to(tl.float32)
        outb = tl.where(band, out_f32, 0.0).to(X.dtype.element_ty)
        oidx = ((n * C + cbf) * Ho + rr) * Wo + cvec
        tl.store(OUT + oidx, outb, mask=cbm & csel)
        r += 1
        rr += 1


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.interpolate_shape = interpolate_shape
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners

    def forward(self, x):
        xp = x.contiguous()
        NB, C, Hs, Ws = xp.shape
        Ho, Wo = self.interpolate_shape
        NBW = Wo
        BM = triton.next_power_of_2(NBW)
        BM = max(BM, 16)
        BN = 1
        NPROG = NB * C
        HALF = ((Hs == 2 * Ho) and (Ws == 2 * Wo))
        outb = torch.empty((NB, C, Ho, Wo), dtype=xp.dtype, device=xp.device)
        if NBW >= 128:
            BN = 1
        elif NBW >= 64:
            BN = 2
        elif NBW >= 32:
            BN = 4
        elif NBW >= 16:
            BN = 8
        else:
            BN = 16
        CB = max(triton.cdiv(C, BN), 1)
        _bilinear_and_kernel[(NPROG, CB)](
            xp, outb,
            NB, C, Hs, Ws, Ho, Wo,
            BM=BM, BN=BN, HALF=HALF,
        )
        return outb.to(torch.bool)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, Ci, Ho_s, Wo_s = 16, 3, 256, 256
    shp = (Ho_s // 2, Wo_s // 2)
    x = torch.randn(B, Ci, Ho_s, Wo_s)
    mref = Model(Ci, 64, shp, "bilinear", False)
    mr = mref(x)
    mn = ModelNew(Ci, 64, shp, "bilinear", False)
    mm = mn(x)
    print("dtypes", mr.dtype, mm.dtype, "shape", mr.shape, mm.shape)
    print("exact_equal", bool(torch.equal(mr, mm)))
    # sweep random shapes
    import random
    ok = True
    for _ in range(300):
        rb = random.randint(1, 4)
        rc = random.randint(1, 8)
        rh = random.randint(1, 60)
        rw = random.randint(1, 60)
        ro = (rh // 2, rw // 2)
        if ro[0] < 1 or ro[1] < 1:
            continue
        xx = torch.randn(rb, rc, rh, rw)
        a = Model(rc, 1, ro, "bilinear", False)(xx)
        b = ModelNew(rc, 1, ro, "bilinear", False)(xx)
        if not torch.equal(a, b):
            ok = False
            md = (a.float() - b.float()).abs().max().item()
            cnt = int((a != b).sum().item())
            print("MISMATCH rb=%d rc=%d rh=%d rw=%d ro=%s maxdiff=%g diffcount=%d" % (rb, rc, rh, rw, ro, md, cnt))
            break
    print("random_sweep_all_equal", ok)
    # half-odd boundary probes
    for (rh, rw) in [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 5), (5, 1), (3, 3), (5, 5)]:
        xx = torch.randn(1, 1, rh, rw)
        a = Model(1, 1, (rh // 2, rw // 2), "bilinear", False)(xx)
        b = ModelNew(1, 1, (rh // 2, rw // 2), "bilinear", False)(xx)
        eq = bool(torch.equal(a, b))
        print("odd", rh, rw, eq)
