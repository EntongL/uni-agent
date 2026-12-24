import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, B, OUT,
    Bsz, Cin, Wd, Cout, K,
    BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    offs_k = tl.arange(0, BLOCK_K)
    offs_c = tl.arange(0, BLOCK_K)  # Cin fits (Cin <= BLOCK_K)
    wmask = offs_w < Wd
    cmask = offs_c < Cin
    kmask = offs_k < K

    base = pid_b * Cin * Wd

    # in1[c, w] = X[b, c, w - k + K - 1] -> shape [Cin, BW]
    idx1 = offs_c[:, None] * Wd + (offs_w[None, :] - offs_k[:, None] + (K - 1))
    in1 = tl.load(X + base + idx1,
                  mask=(cmask[:, None] & wmask[None, :]
                        & (offs_w[None, :] >= offs_k[:, None])
                        & (offs_w[None, :] + (K - 1) - offs_k[:, None] < Wd)),
                  other=0.0)  # [Cin, BW]

    # wt1[c, k] = W[oc, c, k]
    wt1 = tl.load(W + pid_oc * Cin * K + offs_c[:, None] * K + offs_k[None, :],
                  mask=(cmask[:, None] & kmask[None, :]), other=0.0)  # [Cin, K]
    b1 = tl.load(B + pid_oc)

    # out1[w] = sum_c,k in1[c,w-k+K-1]*wt1[c,k]  == sum_c in1[c,w] * wrev[c]
    # wrev[c] = sum_k wt1[c,k] where t_k = w - k + K - 1 == w  -> k = w + K - 1 - t
    # For fixed output w and channel c, the contributing k is k = K-1 - (t_k - w).
    # Simpler: recompute directly per output w using shifted loads.
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for c in tl.static_range(0, BLOCK_K):
        if c < Cin:
            # gather [BW, K]: in_g[w, k] = X[b, c, w - k + K - 1]
            idxg = (offs_w - offs_k[:, None] + (K - 1))
            ing = tl.load(X + base + c * Wd + idxg,
                          mask=(wmask & (offs_w >= offs_k[:, None])
                                & (offs_w + (K - 1) - offs_k[:, None] < Wd)),
                          other=0.0)  # [K, BW]
            wcv = tl.load(W + pid_oc * Cin * K + c * K + offs_k, mask=kmask, other=0.0)  # [K]
            acc += tl.sum(ing * wcv[:, None], axis=0)

    acc = acc + b1
    outptr = OUT + pid_b * Cout * Wd + pid_oc * Wd + offs_w
    tl.store(outptr, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        Bsz, Cin, Wd = x.shape
        Cout = self.transpose.out_channels
        K = self.transpose.kernel_size[0]

        x = x.contiguous()
        out1 = torch.empty((Bsz, Cout, Wd), device=x.device, dtype=x.dtype)
        out2 = torch.empty((Bsz, Cout, Wd), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        BLOCK_K = max(4, triton.next_power_of_2(max(Cin, Cout, K)))
        grid1 = (Bsz, Cout, triton.cdiv(Wd, BLOCK_W))
        _conv1d_kernel[grid1](
            x, self.transpose.weight.detach(), self.transpose.bias.detach(), out1,
            Bsz, Cin, Wd, Cout, K,
            BLOCK_W=BLOCK_W, BLOCK_K=BLOCK_K,
        )
        _conv1d_kernel[grid1](
            out1, self.conv1d.weight.detach(), self.conv1d.bias.detach(), out2,
            Bsz, Cout, Wd, Cout, K,
            BLOCK_W=BLOCK_W, BLOCK_K=BLOCK_K,
        )
        return out2


if __name__ == "__main__":
    pass
