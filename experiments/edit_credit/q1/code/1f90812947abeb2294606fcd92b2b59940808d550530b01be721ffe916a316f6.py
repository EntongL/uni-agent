import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(X, T,
                      B, C, W, Tdim,
                      BCW, CW,
                      BM, BN):
    """T[b, w, c] = X[b, c, w]  (move channel axis to transpose_dim, W stays last)."""
    b = tl.program_id(0)
    mw = tl.program_id(1)
    mc = tl.program_id(2)
    offw = mw * BN + tl.arange(0, BN)
    offc = mc * BM + tl.arange(0, BM)
    xmask = (offw < W) & (offc < C)
    # read X[b, c, w]
    xv = tl.load(X + (b * C + offc)[:, None] * W + offw[None, :], mask=xmask[:, None], other=0.0)
    # write T[b, w, c]  (row-major: (b*w + w)*C + c)
    tv = tl.trans(xv)
    tptr = T + (b * W + offw)[:, None] * C + offc[None, :]
    tl.store(tptr, tv, mask=xmask[None, :])


@triton.jit
def _conv1d_kernel(X, Wt, Bb, Y,
                   B, Cin, Cout, W, K, P,
                   BCW, CW,
                   BLOCK_M, BLOCK_N, BLOCK_K):
    """Y[b, co, w] = sum_{ci, k} X[b, ci, w + k - P] * Wt[co, ci, k] + Bb[co]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(K):
        xmask = (offs_m < W) & (offs_k < Cin)
        xp = X + (b * Cin + offs_k)[:, None] * W + (offs_m[None, :] + k - P)
        xv = tl.load(xp, mask=xmask, other=0.0)
        wm = (offs_k < Cin) & (offs_n < Cout)
        wp = Wt + offs_n[None, :] * (Cin * K) + offs_k[:, None] * K + k
        wv = tl.load(wp, mask=wm, other=0.0)
        acc = tl.dot(xv, wv, acc)

    bsmask = offs_n < Cout
    bv = tl.load(Bb + offs_n, mask=bsmask, other=0.0)
    acc += bv[None, :]

    ymask = (offs_m < W) & (offs_n < Cout)
    yp = Y + (b * Cout + offs_n)[:, None] * W + offs_m[None, :]
    tl.store(yp, acc, mask=ymask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        B, C, W = x.shape
        Cout = self.transpose.out_channels
        K = self.transpose.kernel_size[0]
        P = self.transpose.padding[0]
        K2 = self.conv1d.kernel_size[0]
        P2 = self.conv1d.padding[0]
        Cout2 = self.conv1d.out_channels
        Cout1 = self.transpose.out_channels
        Cin2 = self.conv1d.in_channels
        dev = x.device

        T = torch.empty((B, W, C), device=dev, dtype=x.dtype)
        TBM, TBN = 16, 64
        tgrid = (B, triton.cdiv(W, TBN), triton.cdiv(C, TBM))
        _transpose_kernel[(tgrid)](x, T, B, C, W, self.transpose_dim, B * C * W, C * W, TBM, TBN)

        X1 = T.view(B, W, C).permute(0, 2, 1).contiguous()  # (B, C, W)
        Y1 = torch.empty((B, Cout1, W), device=dev, dtype=x.dtype)
        Y2 = torch.empty((B, Cout2, W), device=dev, dtype=x.dtype)

        BM = 64
        BN = 64
        BK1 = triton.next_power_of_2(C)
        BK2 = triton.next_power_of_2(Cin2)

        _conv1d_kernel[(triton.cdiv(W, BM), triton.cdiv(Cout1, BN), B)](
            X1, self.transpose.weight, self.transpose.bias, Y1,
            B, C, Cout1, W, K, P, B * C * W, C * W, BM, BN, BK1)

        _conv1d_kernel[(triton.cdiv(W, BM), triton.cdiv(Cout2, BN), B)](
            Y1, self.conv1d.weight, self.conv1d.bias, Y2,
            B, Cin2, Cout2, W, K2, P2, B * Cin2 * W, Cin2 * W, BM, BN, BK2)

        return Y2


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size, in_channels, out_channels, kernel_size = 16, 3, 64, 5
    width, height, stride, padding, transpose_dim = 256, 1, 1, 2, 1

    ref = Model = None
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ref", "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level3_transpose_Conv1d-a5f57c1f31ee46e3aee71994130a1964/reference.py")
    refmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refmod)

    init = refmod.get_init_inputs()
    refm = refmod.Model(*init)
    newm = ModelNew(*init)
    # copy conv weights so both use identical params
    newm.transpose.weight.data = refm.transpose.weight.data.clone()
    newm.transpose.bias.data = refm.transpose.bias.data.clone()
    newm.conv1d.weight.data = refm.conv1d.weight.data.clone()
    newm.conv1d.bias.data = refm.conv1d.bias.data.clone()

    xs = refmod.get_inputs()
    xr = xs[0].clone()
    xn = xs[0].clone()
    yr = refm(xr)
    yn = newm(xn)
    print("shape ref", tuple(yr.shape), "new", tuple(yn.shape))
    d = (yr - yn).abs().max().item()
    rel = (yr - yn).abs().max().item() / (yr.abs().max().item() + 1e-9)
    print("max abs diff", d, "rel", rel)
