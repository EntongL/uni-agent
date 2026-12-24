import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(X, T,
                      B, C, W, Tdim,
                      BM: tl.constexpr, BN: tl.constexpr):
    """T[b, w, c] = X[b, c, w] via elementwise gather (W stays last axis)."""
    b = tl.program_id(0)
    mw = tl.program_id(1)
    mc = tl.program_id(2)
    offw = mw * BN + tl.arange(0, BN)
    offc = mc * BM + tl.arange(0, BM)
    xmask = (offw < W) & (offc < C)
    xv = tl.load(X + (b * C + offc)[:, None] * W + offw[None, :], mask=xmask, other=0.0)
    tptr = T + (b * W + offw)[:, None] * C + offc[None, :]
    tl.store(tptr, xv, mask=xmask)


@triton.jit
def _conv1d_kernel(X, Wt, Bb, Y,
                   B, Cin, Cout, W, K, P,
                   BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr):
    """Y[b, co, w] = sum_{ci, k} X[b, ci, w + k - P] * Wt[co, ci, k] + Bb[co].

    Elementwise gather + tl.sum reduction over (ci, k). X read with strided
    pointer arithmetic (works on the transposed view without a copy)."""
    b = tl.program_id(0)
    pw = tl.program_id(1)
    co = tl.program_id(2)

    offs_w = pw * BLOCK_W + tl.arange(0, BLOCK_W)
    offs_k = tl.arange(0, BLOCK_K)

    wmask = offs_w < W
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(K):
        kmask = (offs_k < Cin) & wmask
        xp = X + (b * Cin + offs_k) * W + (offs_w + k - P)
        xv = tl.load(xp, mask=kmask, other=0.0)
        wp = Wt + co * (Cin * K) + offs_k * K + k
        wv = tl.load(wp, mask=(offs_k < Cin), other=0.0)
        acc += tl.sum(xv * wv, axis=0)

    bv = tl.load(Bb + co)
    acc += bv

    yp = Y + (b * Cout + co) * W + offs_w
    tl.store(yp, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        B, C, W = x.shape
        Cout1 = self.transpose.out_channels
        K = self.transpose.kernel_size[0]
        P = self.transpose.padding[0]
        Cout2 = self.conv1d.out_channels
        Cin2 = self.conv1d.in_channels
        K2 = self.conv1d.kernel_size[0]
        P2 = self.conv1d.padding[0]
        dev = x.device

        T = torch.empty((B, W, C), device=dev, dtype=x.dtype)
        TBM, TBN = 16, 64
        tgrid = (B, triton.cdiv(W, TBN), triton.cdiv(C, TBM))
        _transpose_kernel[(tgrid)](x, T, B, C, W, self.transpose_dim, TBM, TBN)

        X1 = T.permute(0, 2, 1)  # (B, C, W) view; contiguous along W
        Y1 = torch.empty((B, Cout1, W), device=dev, dtype=x.dtype)
        Y2 = torch.empty((B, Cout2, W), device=dev, dtype=x.dtype)

        BK1 = triton.next_power_of_2(C)
        BK2 = triton.next_power_of_2(Cin2)
        BW = 32

        _conv1d_kernel[(B, triton.cdiv(W, BW), Cout1)](
            X1, self.transpose.weight, self.transpose.bias, Y1,
            B, C, Cout1, W, K, P, BW, BK1)

        _conv1d_kernel[(B, triton.cdiv(W, BW), Cout2)](
            Y1, self.conv1d.weight, self.conv1d.bias, Y2,
            B, Cin2, Cout2, W, K2, P2, BW, BK2)

        return Y2


if __name__ == "__main__":
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ref", "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level3_transpose_Conv1d-a5f57c1f31ee46e3aee71994130a1964/reference.py")
    refmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refmod)

    init = refmod.get_init_inputs()
    refm = refmod.Model(*init)
    newm = ModelNew(*init)
    newm.transpose.weight.data = refm.transpose.weight.data.clone()
    newm.transpose.bias.data = refm.transpose.bias.data.clone()
    newm.conv1d.weight.data = refm.conv1d.weight.data.clone()
    newm.conv1d.bias.data = refm.conv1d.bias.data.clone()

    xs = refmod.get_inputs()
    yr = refm(xs[0].clone())
    yn = newm(xs[0].clone())
    print("shape ref", tuple(yr.shape), "new", tuple(yn.shape))
    d = (yr - yn).abs().max().item()
    rel = d / (yr.abs().max().item() + 1e-9)
    print("max abs diff", d, "rel", rel)
