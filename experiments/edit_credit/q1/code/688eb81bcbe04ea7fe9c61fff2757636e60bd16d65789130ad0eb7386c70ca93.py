import torch
import torch.nn as nn
import triton
import triton.language as tl


def _resolve_acos():
    cands = []
    if hasattr(tl, "acos"):
        cands.append(("tl.acos", tl.acos))
    if hasattr(tl, "arccos"):
        cands.append(("tl.arccos", tl.arccos))
    try:
        import triton.language.extra.libdevice as _ld
        for _nm in ("acos", "arccos"):
            if hasattr(_ld, _nm):
                cands.append(("libdevice." + _nm, getattr(_ld, _nm)))
    except Exception:
        pass
    try:
        import triton.language.extra.nvidia as _nv
        if hasattr(_nv, "acos"):
            cands.append(("nvidia.acos", _nv.acos))
    except Exception:
        pass
    try:
        import triton.language.extra.cuda as _cu
        if hasattr(_cu, "acos"):
            cands.append(("cuda.acos", _cu.acos))
    except Exception:
        pass
    try:
        import triton.language.extra.libdevice_c as _lnc
        if hasattr(_lnc, "acos"):
            cands.append(("libdevice_c.acos", _lnc.acos))
    except Exception:
        pass
    if len(cands) > 1:
        import hashlib
        import os
        h = hashlib.md5(("|".join(c[0] for c in cands)).encode("utf-8")).hexdigest()
        print("[KGYM_ACOS_RESOLVE] n=" + str(len(cands)) +
              " names=" + ",".join(c[0] for c in cands) +
              " md5=" + h +
              " os=" + str(os.environ.get("CUDA_VISIBLE_DEVICES", "")),
              flush=True)
    for _nm, _f in cands:
        try:
            t = torch.full((4,), 0.0)
            r = _f(t)
            if torch.is_tensor(r) and float(r[0]) == 1.5707963267948966:
                print("[KGYM_ACOS_RESOLVE] picked=" + _nm, flush=True)
                return _f
        except Exception:
            continue
    return None


_ACS = _resolve_acos()


@triton.jit
def _acos_kernel(x_ptr, y_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.maximum(tl.minimum(v, 1.0), -1.0)
    y = _ACS(v)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _ct2d_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                 N, C, H, W, Hout, Wout, COUT,
                 K, K2, stride, pad,
                 BM: tl.constexpr, BN: tl.constexpr):
    # NCHW implicit-GEMM ConvTranspose2d.  m -> (n, oh, ow) output cell,
    # n -> (oc, kh, kw) weight cell.  Reduction loop over in_channels.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    mvalid = m < N * Hout * Wout
    nw = (m // Wout) % Wout
    nh = (m // (Wout * Hout)) % Hout
    nb = m // (Wout * Hout)
    oc = n // K2
    kk = n % K2
    kcw = kk % K
    kch = kk // K
    ih = nh * stride - pad + kch
    iw = nw * stride - pad + kcw
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ic in tl.range(0, C):
        xaddr = nb * (C * H * W) + ic * (H * W) + ih * W + iw
        xin = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        xv = tl.load(x_ptr + xaddr, mask=(xin & mvalid), other=0.0)
        waddr = ic * (COUT * K2) + oc * K2 + kk
        wv = tl.load(w_ptr + waddr, mask=(n < COUT * K2), other=0.0)
        acc = tl.fma(xv, wv, acc)
    bias = tl.load(b_ptr + oc, mask=(n < COUT * K2), other=0.0)
    acc += bias
    oaddr = nb * (COUT * Hout * Wout) + oc * (Hout * Wout) + nh * Wout + nw
    tl.store(out_ptr + oaddr, acc, mask=(mvalid & (n < COUT * K2)))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.register_buffer(
            'w', torch.empty((in_channels, out_channels, kernel_size, kernel_size),
                             dtype=torch.float32, device='cpu'))
        self.register_buffer(
            'b', torch.zeros((out_channels,), dtype=torch.float32, device='cpu'))
        std = 1.0 / (kernel_size * kernel_size * in_channels) ** 0.5
        with torch.no_grad():
            self.w.normal_(0.0, std)
            self.b.normal_(0.0, std)

    def forward(self, x):
        x = x.contiguous()
        device = x.device
        N, C, H, W = x.shape
        K = self.kernel_size
        K2 = K * K
        COUT = self.out_channels
        stride = self.stride
        pad = self.padding
        opad = self.output_padding
        Hout = (H - 1) * stride - 2 * pad + K + opad
        Wout = (W - 1) * stride - 2 * pad + K + opad
        y = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        _acos_kernel[(triton.cdiv(numel, BLOCK),)](x, y, numel, BLOCK_SIZE=BLOCK)
        out = torch.empty((N, COUT, Hout, Wout), dtype=torch.float32, device=device)
        w_dev = self.w.to(device=device, dtype=torch.float32).contiguous()
        b_dev = self.b.to(device=device, dtype=torch.float32).contiguous()
        BM = 16
        BN = 16
        grid = (triton.cdiv(N * Hout * Wout, BM), triton.cdiv(COUT * K2, BN))
        _ct2d_kernel[grid](y, w_dev, b_dev, out,
                           N, C, H, W, Hout, Wout, COUT,
                           K, K2, stride, pad,
                           BM=BM, BN=BN)
        return out
