import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_linear_kernel(X, W, B, Out, K):
    pid_m = tl.program_id(0)
    rm = pid_m * 64 + tl.arange(0, 64)
    total_l = tl.zeros((64, 64), dtype=tl.float32)
    total_r = tl.zeros((64, 64), dtype=tl.float32)
    kidx = tl.arange(0, 64)
    # W has shape [out_features, in_features] = [K, K]
    # linear: out[i, j] = sum_k x[i, k] * W[j, k]
    # So we need a[64,64] @ Wt[64,64] where Wt[k, j] = W[j, k]
    for k in range(0, K // 64):
        a = tl.load(X + rm[:, None] * K + (k * 64 + kidx)[None, :])
        a = tl.sin(a)
        # load W[j, k] as Wt[k, j] for left half j in [0, K/2)
        wl = tl.load(W + kidx[None, :] * K + (k * 64 + kidx)[:, None])
        # load W[j, k] as Wt[k, j] for right half j in [K/2, K)
        wr = tl.load(W + (K // 2 + kidx)[None, :] * K + (k * 64 + kidx)[:, None])
        total_l += tl.dot(a, wl)
        total_r += tl.dot(a, wr)
    hl = total_l + tl.load(B + kidx)[None, :]
    hr = total_r + tl.load(B + K // 2 + kidx)[None, :]
    result = hl * tl.sigmoid(hr)
    tl.store(Out + rm[:, None] * (K // 2) + kidx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        k = self.dense.in_features
        out = torch.empty(x.shape[0], k // 2, device=x.device, dtype=x.dtype)
        grid = (x.shape[0] // 64,)
        _glu_linear_kernel[grid](x, self.dense.weight, self.dense.bias, out, k)
        return out
