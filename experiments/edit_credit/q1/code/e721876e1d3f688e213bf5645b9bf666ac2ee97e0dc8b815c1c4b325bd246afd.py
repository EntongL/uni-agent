import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                      K: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
                      BK: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr):
    # One fused program per input row:
    #   Linear(->N1) -> ReLU -> Softmax(dim=1) -> Hardtanh -> Linear(->N2)
    # Scalar tl.sum math (no tl.dot) keeps it numerically stable on the NPU and
    # needs exactly one kernel launch.  K/N1/N2 are constexpr so the per-row
    # vectors have compile-time shapes.  Each accumulator is built up with a
    # single assignment (no in-place 1-D +=, which this Triton/NPU build
    # rejects), then bias/relu/softmax/hardtanh are applied.
    m = tl.program_id(0)
    xrow = x_ptr + m * K

    # ---- fc1: pre = x @ w1.T + b1, then ReLU  (shape [N1]) -----------------
    b1 = tl.load(b1_ptr + tl.arange(0, N1)).to(tl.float32)
    pre = b1
    for n0 in tl.range(0, N1, B1):
        rn = n0 + tl.arange(0, B1)
        w1t = tl.load(w1_ptr + rn[:, None] * K + tl.arange(0, BK)[None, :])  # [B1, BK]
        b = tl.load(b1_ptr + rn).to(tl.float32)                              # [B1]
        part = b
        for k0 in range(0, K, BK):
            xt = tl.load(xrow + k0 + tl.arange(0, BK))                       # [BK]
            part = part + tl.sum(w1t * xt[None, :], 1)                       # [B1]
        pre = pre + tl.where(rn < N1, part, 0.0)
    pre = tl.maximum(pre, 0.0)                                               # ReLU

    # ---- softmax over the N1 columns ---------------------------------------
    mx = tl.max(pre, 0)
    e = tl.exp(pre - mx)
    se = tl.sum(e, 0)
    prob = e / se
    prob = tl.minimum(tl.maximum(prob, -1.0), 1.0)                           # Hardtanh

    # ---- fc2: out = prob @ w2.T + b2  (shape [N2]) -------------------------
    # N2 is small, so B2 >= N2 means a single unmasked iteration.
    rn = tl.arange(0, B2)
    w2t = tl.load(w2_ptr + rn[:, None] * N1 + tl.arange(0, N1)[None, :])     # [B2, N1]
    b2 = tl.load(b2_ptr + tl.arange(0, N2)).to(tl.float32)
    out = b2 + tl.sum(w2t * prob[None, :], 1)                                # [B2]

    tl.store(out_ptr + m * N2 + tl.arange(0, N2), out)


class ModelNew(nn.Module):
    """Triton implementation of the reference MLP
    (Linear -> ReLU -> Softmax(dim=1) -> Hardtanh -> Linear).

    The submodule layout (fc1/relu/softmax/hardtanh/fc2) mirrors the reference
    Model so parameters line up; the whole operator is computed by a single
    fused Triton kernel that does one program per input row.
    """

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        _fused_mlp_kernel[(M,)](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            K, N1, N2, BK=64, B1=64, B2=16,
        )
        return out
