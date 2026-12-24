import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_bias_kernel(
    X, W, CB, BIAS, OUT,
    IC, OC, WLEN, K, OUT_LEN,
):
    pid = tl.program_id(0)
    b = pid // OC
    oc = pid % OC

    ic_idx = tl.arange(0, IC)
    t_idx = tl.arange(0, OUT_LEN)
    k_idx = tl.arange(0, K)

    # act[b, ic, t] for t in [0, OUT_LEN)  (OUT_LEN <= WLEN)
    act = tl.load(X + b * IC * WLEN + ic_idx[:, None] * WLEN + t_idx[None, :])
    act = tl.log1p(tl.exp(act))

    # weight[oc, ic, k] -> [IC, K]
    w = tl.load(W + oc * IC * K + ic_idx[:, None] * K + k_idx[None, :])
    cb = tl.load(CB + oc)
    bias = tl.load(BIAS + oc)

    # out[b, oc, t] = sum_{ic,k} w[ic,k] * act[b, ic, t+k] + cb + bias
    acc = tl.zeros((OUT_LEN,), dtype=act.dtype)
    for k in tl.range(0, K):
        xk = tl.load(X + b * IC * WLEN + ic_idx[:, None] * WLEN + (t_idx[None, :] + k))
        xk = tl.log1p(tl.exp(xk))
        wk = tl.load(W + oc * IC * K + ic_idx * K + k)  # [IC]
        acc += tl.sum(xk * wk[:, None], axis=0)
    acc += cb + bias
    tl.store(OUT + b * OC * OUT_LEN + oc * OUT_LEN + t_idx, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.softplus(x)
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)
        x = x + self.bias
        return x

    def forward_triton(self, x):
        B, IC, WLEN = x.shape
        W = self.conv1d.weight
        CB = self.conv1d.bias
        OC = W.shape[0]
        K = W.shape[2]
        OUT_LEN = WLEN - K + 1
        out = torch.empty((B, OC, OUT_LEN), device=x.device, dtype=x.dtype)
        grid = (B * OC,)
        _softplus_conv1d_bias_kernel[grid](
            x, W, CB, self.bias, out,
            IC, OC, WLEN, K, OUT_LEN,
        )
        return out


if __name__ == "__main__":
    ref = Model(3, 16, 3, (16, 1))
    cand = ModelNew(3, 16, 3, (16, 1))
    cand.conv1d.weight = ref.conv1d.weight
    cand.conv1d.bias = ref.conv1d.bias
    cand.bias = ref.bias
    x = torch.randn(128, 3, 256)
    r = ref(x)
    c = cand.forward_triton(x)
    print("shapes", tuple(r.shape), tuple(c.shape))
    print("max abs err", (r - c).abs().max().item())
    print("allclose", torch.allclose(r, c, atol=1e-4, rtol=1e-4))
