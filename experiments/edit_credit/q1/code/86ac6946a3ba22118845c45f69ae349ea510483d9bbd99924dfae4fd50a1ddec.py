import torch
import triton
import triton.language as tl


# Generic single-output-element axis reduction of clip(x, 0, hi) averaged over the
# reduction axis, expressed entirely through strides so one kernel serves either
# reduction axis of a contiguous 2D tensor.
#
#   out[oo] = (1 / red_len) * sum_{k} clip( X[oo * out_base_stride + k * red_stride], 0, hi)
#
# reduce-last-dim  (mean over cols, keep rows): OUT_LEN=R, red_len=C, out_base_stride=C, red_stride=1
# reduce-first-dim (mean over rows, keep cols): OUT_LEN=C, red_len=R, out_base_stride=1, red_stride=C
@triton.jit
def _clip_mean_axis(
    X, OUT,
    OUT_LEN, red_len,
    out_base_stride, red_stride,
    hi,
    BLOCK_OUT: tl.constexpr,
    BLOCK_RE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_o = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mo = offs_o < OUT_LEN

    base = offs_o * out_base_stride          # (BLOCK_OUT,)
    acc = tl.zeros((BLOCK_OUT,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_OUT,), dtype=X.dtype.element_ty)

    offs_k = tl.arange(0, BLOCK_RE)
    for k0 in tl.range(0, red_len, BLOCK_RE):
        kk = k0 + offs_k
        mk = kk < red_len
        ptrs = X + base[:, None] + (kk * red_stride)[None, :]
        m2 = mo[:, None] & mk[None, :]
        x = tl.load(ptrs, mask=m2, other=0.0)
        x = tl.minimum(tl.maximum(x, 0.0), hi)
        acc += tl.sum(x, axis=1)
        cnt += tl.sum(tl.where(mk, 1.0, 0.0).to(X.dtype.element_ty)[None, :], axis=1)

    mean = acc / cnt
    tl.store(OUT + offs_o, mean, mask=mo)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        hi = float(self.clip_value)
        mvn = int(self.mean_value)
        x2 = x.contiguous()
        dt = x2.dtype
        dev = x2.device

        R = x2.shape[0]
        C = x2.shape[1]

        if mvn == 1:
            OUT_LEN = R
            red_len = C
            out_base_stride = C
            red_stride = 1
            out = torch.empty((R,), device=dev, dtype=dt)
        else:
            OUT_LEN = C
            red_len = R
            out_base_stride = 1
            red_stride = C
            out = torch.empty((C,), device=dev, dtype=dt)

        BLOCK_RE = 128
        BLOCK_OUT = 1
        grid = (triton.cdiv(OUT_LEN, BLOCK_OUT),)
        _clip_mean_axis[grid](
            x2, out,
            OUT_LEN, red_len,
            out_base_stride, red_stride,
            hi,
            BLOCK_OUT=BLOCK_OUT, BLOCK_RE=BLOCK_RE,
        )
        return out
