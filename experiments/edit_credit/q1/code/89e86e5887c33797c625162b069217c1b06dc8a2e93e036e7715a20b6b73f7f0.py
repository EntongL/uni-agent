import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, OUT,
                        B, C, H, W,
                        K, d, p, s,
                        LH, LW, L,
                        SP_BLOCK: tl.constexpr, CB: tl.constexpr, NCC: tl.constexpr):
    # 3 program_id axes (axis must be 0/1/2) and TOTAL programs <= 65535.
    #   axis0 = pid_b   (B)
    #   axis1 = pid1    (K*K, covers kh,kw): pid_kh = pid1//K, pid_kw = pid1%K
    #   axis2 = pid_sp  (NSP = L // SP_BLOCK spatial blocks)
    # Each program: fixed (b, kh, kw); vector tile of SP_BLOCK consecutive flat
    # spatial indices l = base + sp; loop channels in CB tiles (static, NCC tiles).
    # LOAD is masked by src-validity (OOB source -> default 0 = zero pad).
    # STORE writes every (c, l) output element (all are real unfold positions),
    # so OOB source positions correctly become relu(0)=0.
    pid_b = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid_sp = tl.program_id(2)

    pid_kh = pid1 // K
    pid_kw = pid1 % K

    # flat spatial index l in [0, L); LH rows of LW each.
    lbase = pid_sp * SP_BLOCK
    sp = tl.arange(0, SP_BLOCK)
    l = lbase + sp

    lh = l // LW
    lw = l % LW
    src_h = lh * s + pid_kh * d - p
    src_w = lw * s + pid_kw * d - p
    valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    # per-element source offset (b,c,src_h,src_w) -> src_h*W+src_w varies per l
    xrow = pid_b * C * H * W + src_h * W + src_w  # [SP_BLOCK]
    # F.unfold second-dim index = c*(K*K) + (kh*K+kw); flat offset = that*L + l.
    obase = pid_b * (C * K * K) * L + (pid_kh * K + pid_kw) * L  # scalar

    cb = tl.arange(0, CB)
    for cc in tl.static_range(NCC):
        c0 = cc * CB
        c = c0 + cb
        cm = c < C
        # load X[b, c, src_h, src_w] -> 2D [SP_BLOCK, CB]; OOB -> 0 (zero pad)
        off = xrow[:, None] + c[None, :] * H * W
        val = tl.load(X + off, mask=valid[:, None] & cm[None, :])
        val = tl.maximum(val, 0.0)
        # store OUT[b, c*KKW+(kh*K+kw), l] -> obase + c*KKW*L + l ; always written
        ooff = obase + c[None, :] * (K * K) * L + l[:, None]
        tl.store(OUT + ooff, val, mask=cm[None, :])


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        d = self.dilation
        p = self.padding
        s = self.stride
        LH = (H + 2 * p - d * (K - 1) - 1) // s + 1
        LW = (W + 2 * p - d * (K - 1) - 1) // s + 1
        L = LH * LW
        out = torch.empty((B, C * K * K, L), dtype=x.dtype, device=x.device)

        SP_BLOCK = 8
        NSP = L // SP_BLOCK          # 1024 // 8 = 128
        CB = 16
        NCC = (C + CB - 1) // CB     # 16 // 16 = 1
        KKW = K * K
        grid = (B, KKW, NSP)         # 32 * 9 * 128 = 36864 <= 65535
        assert grid[0] * grid[1] * grid[2] <= 65535, "grid too large"
        _relu_unfold_kernel[grid](x, out, B, C, H, W, K, d, p, s, LH, LW, L,
                                  SP_BLOCK=SP_BLOCK, CB=CB, NCC=NCC)
        return out
