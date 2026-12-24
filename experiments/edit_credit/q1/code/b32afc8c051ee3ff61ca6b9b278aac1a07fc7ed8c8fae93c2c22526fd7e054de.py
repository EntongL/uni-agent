import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _two_conv1d_kernel(
    X, W1, B1, W2, B2, OUT,
    B, C1, C2, L, Lout, K, pad,
    BLOCK_L: tl.constexpr, BLOCK_C2: tl.constexpr,
):
    """Fused sequential two Conv1d (stride=1, same padding, K odd).

    out[b, oc2, p] = B2[oc2] + sum_{oc1} sum_{k2}
        W2[oc2, oc1, k2] * (B1[oc1] + sum_{ic} sum_{k1} W1[oc1,ic,k1]*x[b,ic,p+pad-k1])
    """
    b = tl.program_id(0)
    oc2 = tl.program_id(1)
    p = tl.program_id(2)

    offs_k2 = tl.arange(0, K)
    offs_ic = tl.arange(0, C1)

    # --- conv1: y[oc1, l] for all oc1 (C1) and l in [p+pad-k2, p+pad-k2+K1-1] over k2
    # Build the y accumulator of shape [K, C1] -> y[k2][oc1]
    # y[oc1, l] = B1[oc1] + sum_ic sum_k1 W1[oc1,ic,k1] * x[b,ic,l+pad-k1]
    # l = p + pad - k2 ;  k1 index: x[b, ic, p+pad-k2+pad-k1]
    # x index = p + 2*pad - k2 - k1
    # valid x index in [0, L)
    y = tl.zeros((K, C1), dtype=tl.float32)
    for oc1 in range(C1):
        b1v = tl.load(B1 + oc1).to(tl.float32)
        for k1 in range(K):
            # x[b, ic, p + 2*pad - k2 - k1] for ic in [0,C1)
            xidx = p + 2 * pad - k2 - k1
            valid = (xidx >= 0) & (xidx < L)
            xvals = tl.load(X + b * (C1 * L) + offs_ic[None, :] * L + xidx[None, :],
                            mask=valid[None, :], other=0.0).to(tl.float32)
            w1v = tl.load(W1 + oc1 * (C1 * K) + offs_ic * K + k1).to(tl.float32)
            y = y + xvals * w1v
        y = y + b1v

    # --- conv2: out = B2[oc2] + sum_k2 W2[oc2,oc1,k2] * y[k2][oc1]
    b2v = tl.load(B2 + oc2).to(tl.float32)
    acc = tl.zeros((BLOCK_C2,), dtype=tl.float32) + b2v
    for k2 in range(K):
        # w2[oc2, oc1, k2] for oc1 in [0, C1)
        w2v = tl.load(W2 + oc2 * (C1 * K) + offs_ic * K + k2).to(tl.float32)
        yk = tl.load(y + k2 * C1 + offs_ic)
        acc += tl.sum(yk * w2v, axis=1)

    tl.store(OUT + b * (C2 * Lout) + oc2 * Lout + p, acc)


def _launch_two_conv1d(x, w1, b1, w2, b2, B, C1, C2, L, K, pad):
    Lout = L
    out = torch.empty((B, C2, Lout), dtype=x.dtype, device=x.device)
    BLOCK_C2 = 16
    grid = (B, C2, Lout)
    _two_conv1d_kernel[grid](
        x, w1, b1, w2, b2, out,
        B, C1, C2, L, Lout, K, pad,
        BLOCK_L=1, BLOCK_C2=BLOCK_C2,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        if self.transpose_dim != 1:
            x = torch.transpose(x, 1, self.transpose_dim)
        else:
            x = x.contiguous()
        B, C1, L = x.shape
        C2 = self.transpose.out_channels
        K = self.transpose.kernel_size[0]
        pad = self.transpose.padding[0]
        w1 = self.transpose.weight.detach()
        b1 = self.transpose.bias.detach()
        w2 = self.conv1d.weight.detach()
        b2 = self.conv1d.bias.detach()
        out = _launch_two_conv1d(x, w1, b1, w2, b2, B, C1, C2, L, K, pad)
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
