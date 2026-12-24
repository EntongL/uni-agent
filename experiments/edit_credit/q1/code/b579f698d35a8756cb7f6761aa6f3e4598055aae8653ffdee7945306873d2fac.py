import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                      K: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
                      BK: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr):
    # One fused program per input row:
    #   Linear(->N1) -> ReLU -> Softmax(dim=1) -> Hardtanh -> Linear(->N2)
    #
    # The two GEMMs use tl.dot (the only matrix primitive that is correct on
    # this Triton/NPU build; 1-D scalar GEMMs trip make_shape_compatible).  The
    # per-row activations (relu/softmax/hardtanh) are scalar 1-D math.  Because
    # everything is in a single kernel there is exactly one launch.
    m = tl.program_id(0)
    xrow = x_ptr + m * K

    # ---- fc1: pre = x @ w1.T + b1  (row vector [1, N1]) --------------------
    r0 = tl.arange(0, 1)
    rk = tl.arange(0, BK)
    rn1 = tl.arange(0, BN1)
    acc1 = tl.zeros((1, BN1), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(xrow[None, :] + k0 + rk[None, :])          # [1, BK]
        w = tl.load(w1_ptr + rn1[None, :] * K + (k0 + rk)[:, None])  # [BK, BN1]
        acc1 = tl.dot(x, w, acc1)
    b1 = tl.load(b1_ptr + rn1).to(tl.float32)                  # [BN1]
    pre = acc1[0, :] + b1[None, :]                             # [1, BN1]
    pre = tl.maximum(pre, 0.0)                                 # ReLU

    # ---- softmax over the N1 columns ---------------------------------------
    mx = tl.max(pre, 1)                                        # [1, 1]
    e = tl.exp(pre - mx)
    se = tl.sum(e, 1)                                          # [1, 1]
    prob = e / se
    prob = tl.minimum(tl.maximum(prob, -1.0), 1.0)             # Hardtanh

    # ---- fc2: out = prob @ w2.T + b2  (row vector [1, N2]) -----------------
    rn2 = tl.arange(0, BN2)
    rk2 = tl.arange(0, N1)
    acc2 = tl.zeros((1, BN2), dtype=tl.float32)
    w2 = tl.load(w2_ptr + rn2[None, :] * N1 + rk2[:, None])    # [N1, BN2]
    acc2 = tl.dot(prob, w2, acc2)
    b2 = tl.load(b2_ptr + rn2).to(tl.float32)                  # [BN2]
    out = acc2[0, :] + b2[None, :]                             # [1, BN2]

    tl.store(out_ptr + m * N2 + rn2[None, :], out)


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
            K, N1, N2, BK=32, BN1=512, BN2=16,
        )
        return out
