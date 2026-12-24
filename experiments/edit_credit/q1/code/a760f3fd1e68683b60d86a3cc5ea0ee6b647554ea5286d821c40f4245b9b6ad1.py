import torch
import triton
import triton.language as tl


@triton.jit
def _sm_lr_kern(Xd, Od, n_feat, slope_val, BF: tl.constexpr):
    pid0 = tl.program_id(0)
    fofs = tl.arange(0, BF)
    fmk = (fofs < n_feat).to(tl.int1)

    ptr_in = Xd + (pid0.to(tl.int64)) * n_feat + fofs
    raw = tl.load(ptr_in, mask=fmk, other=0.0)

    # For softmax: we need to handle padding carefully
    # Set padded values to a very negative number for exp purposes
    raw_soft = tl.where(fmk, raw, -10000.0)

    rmx = tl.max(raw_soft, axis=0)
    shifted = raw_soft - rmx
    exv = tl.exp(shifted)
    # Zero out padded positions
    exv = tl.where(fmk, exv, 0.0)
    sm_sum = tl.sum(exv, axis=0)
    sm_out = exv / sm_sum

    # LeakyReLU (softmax outputs are positive, so this is identity)
    final = tl.where(sm_out >= 0.0, sm_out, sm_out * slope_val)

    ptr_out = Od + (pid0.to(tl.int64)) * n_feat + fofs
    tl.store(ptr_out, final, mask=fmk)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self._slope = negative_slope

    def forward(self, x):
        xc = x.contiguous()
        M_dim = xc.shape[0]
        N_dim = xc.shape[1]
        BF_ct = triton.next_power_of_2(N_dim)
        result = torch.empty((M_dim, N_dim), device=xc.device, dtype=xc.dtype)
        _sm_lr_kern[(M_dim,)](xc, result, N_dim, self._slope, BF=BF_ct)
        return result
