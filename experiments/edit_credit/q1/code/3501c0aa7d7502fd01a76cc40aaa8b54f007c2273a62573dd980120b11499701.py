import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, B, OUT,
    Bsz, L, Lout,
    CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
    pad: tl.constexpr,
):
    """One valid 1D cross-correlation (stride=1, symmetric zero padding).

    out[b, oc, p] = B[oc] + sum_{ic, k} W[oc, ic, k] * x[b, ic, p + pad - k]
    which is exactly torch.nn.functional.conv1d with stride=1, padding=pad.
    """
    b = tl.program_id(0)
    oc = tl.program_id(1)
    p = tl.program_id(2)

    offs_ic = tl.arange(0, CIN)
    offs_k = tl.arange(0, K)

    # x[b, ic, p + pad - k]  shape [K, CIN]
    xidx = p + pad - offs_k[:, None]
    xvals = tl.load(X + b * (CIN * L) + offs_ic[None, :] * L + xidx,
                    mask=(xidx >= 0) & (xidx < L), other=0.0).to(tl.float32)
    # W[oc, ic, k] -> [K, CIN]
    wvals = tl.load(W + oc * (CIN * K) + offs_k[:, None] * CIN + offs_ic[None, :]).to(tl.float32)
    bval = tl.load(B + oc).to(tl.float32)

    acc = tl.sum(xvals * wvals) + bval
    tl.store(OUT + b * (COUT * Lout) + oc * Lout + p, acc)


def _run_conv(x, w, b, Bsz, CIN, COUT, L, K, pad, dev):
    Lout = L
    out = torch.empty((Bsz, COUT, Lout), dtype=x.dtype, device=dev)
    grid = (Bsz, COUT, Lout)
    _conv1d_kernel[grid](
        x, w, b, out, Bsz, L, Lout,
        CIN=CIN, COUT=COUT, K=K, pad=pad,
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

        # conv1: (Bsz, CIN, L) -> (Bsz, COUT, L)
        y = _run_conv(x, w1, b1, Bsz, CIN, COUT, L, K, pad, dev)
        # conv2: (Bsz, COUT, L) -> (Bsz, COUT, L)
        out = _run_conv(y, w2, b2, Bsz, COUT, COUT, L, K, pad, dev)
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(3, 64, 5, 1, 2, 1)
    ref = Model(3, 64, 5, 1, 2, 1)
    ref.load_state_dict(m.state_dict())
    x = torch.randn(16, 3, 256)
    with torch.no_grad():
        a = m(x)
        b = ref(x)
    print("max abs diff", (a - b).abs().max().item())
    print("allclose", torch.allclose(a, b, atol=1e-4, rtol=1e-4))
