import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_sum_kernel(X, OUT,
                       S0, S1, S2,
                       LD0, LD1, LD2,
                       LSZ, TSZ,
                       BLOCK_L: tl.constexpr, BLOCK_T: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_l = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    lm = offs_l < LSZ
    tm = offs_t < TSZ
    mask2 = lm[:, None] & tm[None, :]

    base = X + offs_l[:, None] * LD0 + offs_t[None, :] * LD2
    if LD1 == 0:
        offs_m = tl.arange(0, BLOCK_M)
        acc = tl.zeros((BLOCK_L, BLOCK_T), dtype=X.dtype.element_ty)
        for m0 in range(0, S0, BLOCK_M):
            mm = m0 + offs_m
            ptrs = base + mm[None, :, None] * LD1
            mmask = (mm[None, :, None] < S0) & mask2[:, None, :]
            x = tl.load(ptrs, mask=mmask, other=0.0)
            acc += tl.sum(x, axis=1)
        tl.store(OUT + offs_l[:, None] * S2 + offs_t[None, :], acc, mask=mask2)
    else:
        offs_r = tl.arange(0, BLOCK_R)
        ptrs = base[:, :, None] + offs_r[None, None, :] * LD1
        rmask = (offs_r[None, None, :] < S1) & mask2[:, :, None]
        vals = tl.load(ptrs, mask=rmask, other=0.0)
        s = tl.sum(vals, axis=2)
        tl.store(OUT + offs_l[:, None] * S2 + offs_t[None, :], s, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.shape = tuple(input_shape)

    def forward(self, x):
        x = x.contiguous()
        s0, s1, s2 = x.shape[0], x.shape[1], x.shape[2]
        if self.dim == 0:
            ld0, ld1, ld2 = 0, s1, 1
            lsz, tsz = 1, s1 * s2
            out_shape = (s1, s2)
        elif self.dim == 1:
            ld0, ld1, ld2 = s1 * s2, s2, 1
            lsz, tsz = s0, s2
            out_shape = (s0, s2)
        else:
            ld0, ld1, ld2 = s2, 0, 1
            lsz, tsz = s0 * s1, 1
            out_shape = (s0, s1)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_L = 16
        BLOCK_T = 64
        BLOCK_M = 64
        BLOCK_R = 64
        grid = (triton.cdiv(lsz, BLOCK_L), triton.cdiv(tsz, BLOCK_T))
        _reduce_sum_kernel[grid](
            x, out, s0, s1, s2, ld0, ld1, ld2, lsz, tsz,
            BLOCK_L=BLOCK_L, BLOCK_T=BLOCK_T, BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
