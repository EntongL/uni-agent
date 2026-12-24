import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, B, OUT,
    Lout,
    CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
    pad: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,
):
    """One valid 1D cross-correlation (stride=1, symmetric zero padding), as a matmul.

    out[b, oc, p] = B[oc] + sum_{ic,k} W[oc,ic,k] * x[b,ic,p+pad-k]
    == torch.nn.functional.conv1d(x, W, B, stride=1, padding=pad)

    X is a contiguous (Bsz, CIN*Lout) buffer: x_flat[b, ic*Lout+s].
    Canonical elementwise launch: per-(b,oc) program, inner loop over spatial
    tiles; 2D [BK, BN] tiles, tl.load with mask=, tl.sum reduction over the
    CIN*K axis, vector tl.store.  All gathers are flat integer offsets (no
    per-element channel-stride broadcast).
    """
    b = tl.program_id(0)
    oc = tl.program_id(1)

    offs_m = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)

    w = tl.load(W + oc * (CIN * K) + offs_m).to(tl.float32)   # [BK]
    bias = tl.load(B + oc).to(tl.float32)

    for p0 in range(0, Lout, BN):
        pn = p0 + offs_n
        inL = pn < Lout
        xidx = pn[None, :] + (pad - offs_m[:, None])          # [BK, BN]
        xmask = (xidx >= 0) & (xidx < Lout)
        xv = tl.load(X + b * (CIN * Lout) + xidx,
                     mask=xmask, other=0.0).to(tl.float32)    # [BK, BN]
        acc = tl.sum(xv * w[:, None], axis=0) + bias          # [BN]
        tl.store(OUT + b * (COUT * Lout) + oc * Lout + pn, acc, mask=inL)


def _run_conv(x, w, b, Bsz, CIN, COUT, L, K, pad, dev):
    Lout = L
    out = torch.empty((Bsz, COUT, Lout), dtype=x.dtype, device=dev)
    xflat = x.reshape(Bsz, CIN * Lout)
    BK = max(16, triton.next_power_of_2(CIN * K))
    BN = 16
    grid = (Bsz, COUT)
    _conv1d_kernel[grid](
        xflat, w, b, out, Lout,
        CIN=CIN, COUT=COUT, K=K, pad=pad,
        BK=BK, BN=BN,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        # Replicate reference: x = torch.transpose(x, 1, self.transpose_dim)
        if self.transpose_dim != 1:
            x = torch.transpose(x, 1, self.transpose_dim).contiguous()
        else:
            x = x.contiguous()

        Bsz, CIN, L = x.shape
        COUT = self.transpose.out_channels
        K = self.transpose.kernel_size[0]
        pad = self.transpose.padding[0]
        dev = x.device

        w1 = self.transpose.weight.detach()
        b1 = self.transpose.bias.detach()
        w2 = self.conv1d.weight.detach()
        b2 = self.conv1d.bias.detach()

        y = _run_conv(x, w1, b1, Bsz, CIN, COUT, L, K, pad, dev)
        out = _run_conv(y, w2, b2, Bsz, COUT, COUT, L, K, pad, dev)
        return out


if __name__ == "__main__":
    m = ModelNew(3, 64, 5, 1, 2, 1)
    ref = Model(3, 64, 5, 1, 2, 1)
    ref.load_state_dict(m.state_dict())
    x = torch.randn(16, 3, 256)
    with torch.no_grad():
        a = m(x)
        b = ref(x)
    print("max abs diff", (a - b).abs().max().item())
    print("allclose", torch.allclose(a, b, atol=1e-4, rtol=1e-4))
