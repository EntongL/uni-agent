import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, Out,
                  M, K, H, O,
                  BLOCK: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # Fuses: isnan -> sigmoid -> fc1 -> sigmoid -> fc2
    # X: [M, K]; W1: [H, K]; B1: [H]; W2: [O, H]; B2: [O]; Out: [M, O]
    # All programs cooperate to compute the shared hidden sig2 = sigmoid(fc1(sig1)).
    n_h_tiles = tl.cdiv(H, BLOCK)
    total = M * n_h_tiles
    for t in range(tl.program_id(0), total, tl.num_programs(0)):
        m = t // n_h_tiles
        h0 = (t % n_h_tiles) * BLOCK
        offs_h = h0 + tl.arange(0, BLOCK)
        mask_h = offs_h < H
        offs_m = m * BM + tl.arange(0, BM)
        mask_m = offs_m < M

        acc = tl.zeros((BM, BLOCK), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            offs_k = k * BK + tl.arange(0, BK)
            mask_k = offs_k < K
            x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            s1 = tl.sigmoid(tl.where(x != x, 1.0, 0.0))
            w1 = tl.load(W1 + offs_h[:, None] * K + offs_k[None, :],
                         mask=mask_h[:, None] & mask_k[None, :], other=0.0)
            acc += tl.dot(s1, tl.trans(w1))
        b1 = tl.load(B1 + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc += b1[None, :]
        sig2 = tl.sigmoid(acc)
        tl.store(Out + offs_m[:, None] * H + offs_h[None, :], sig2,
                 mask=mask_m[:, None] & mask_h[None, :])

    # fc2: out[m, o] = sum_h sig2[m, h] * W2[o, h] + B2[o]
    for o in range(0, O):
        for m in range(0, M):
            offs_h = tl.arange(0, BLOCK)
            mask_h = offs_h < H
            s2 = tl.load(Out + m * H + offs_h, mask=mask_h, other=0.0)
            w2 = tl.load(W2 + o * H + offs_h, mask=mask_h, other=0.0)
            val = tl.sum(s2 * w2) + tl.load(B2 + o).to(tl.float32)
            tl.store(Out + m * O + o, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.fc1.out_features
        O = self.fc2.out_features
        out = torch.empty(M, O, device=x.device, dtype=torch.float32)
        _fused_kernel[(64,)](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            M, K, H, O, BLOCK=16, BM=16, BK=16)
        return out
