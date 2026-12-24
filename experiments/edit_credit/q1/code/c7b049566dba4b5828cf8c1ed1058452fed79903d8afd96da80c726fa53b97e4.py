import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_onehot_kernel(X_ptr, Out_ptr,
                                  stride_xm, stride_xn,
                                  stride_om, stride_on,
                                  NC: tl.constexpr,
                                  BN: tl.constexpr):
    pid_m = tl.program_id(0)

    # offsets for input row
    offs_n = tl.arange(0, BN)
    mask_n = offs_n < NC

    x_row_ptrs = X_ptr + pid_m * stride_xm + offs_n * stride_xn
    x_vals = tl.load(x_row_ptrs, mask=mask_n, other=float('-inf'))

    # Online softmax: max, exp, sum, normalize
    m_i = tl.max(x_vals, 0)
    p = tl.exp(x_vals - m_i)
    l_i = tl.sum(p, 0)
    sm = p / l_i

    # argmax first-occurrence on normalized probabilities
    sm_max = tl.max(sm, 0)
    eq_mask = (sm == sm_max) & mask_n
    # encode first-true by minimizing index among equals
    cand_idx = tl.where(eq_mask, offs_n, BN)
    amax_pos = tl.min(cand_idx, 0)

    # scatter one-hot int64 row
    offs_oc = tl.arange(0, BN)
    oc_mask = offs_oc < NC
    oh_val = tl.where(offs_oc == amax_pos, 1, 0).to(tl.int64)
    out_ptrs = Out_ptr + pid_m * stride_om + offs_oc * stride_on
    tl.store(out_ptrs, oh_val, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dim = int(dim)

    def forward(self, x):
        M, N = x.shape
        NC = self.num_classes
        BN = max(triton.next_power_of_2(N), triton.next_power_of_2(NC), 2)
        out = torch.empty((M, NC), dtype=torch.int64, device=x.device)
        _fused_softmax_onehot_kernel[(M,)](
            x, out,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            NC=NC, BN=BN,
            num_warps=1,
        )
        return out
