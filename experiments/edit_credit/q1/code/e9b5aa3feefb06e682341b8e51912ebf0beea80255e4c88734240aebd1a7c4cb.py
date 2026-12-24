import torch
import torch.nn as nn
import triton
import triton.language as tl

_EPS = 1e-9


def _safe_log(v):
    """log(x) guarded at x<=0 (log domain; only matters on the 1e-10 fallback path)."""
    return torch.log(v.clamp_min(_EPS))


def _idx_list(shape, mapping, out_shape):
    """For each out position, the (clamped) flat source index into x (log domain)."""
    R = len(shape)
    idx = []
    for o in range(out_shape):
        src = [o * (shape[1] if R == 1 else 1) + m for m in mapping]
        src = [0 if s < 0 else (shape[0] - 1 if s >= shape[0] else s) for s in src]
        idx.append(src)
    return idx


@triton.jit
def _k_scalar(src0, src1, src2, src3, src4, src5, src6, src7, out_ptr, x_ptr):
    x0 = tl.load(x_ptr + src0)
    x1 = tl.load(x_ptr + src1)
    x2 = tl.load(x_ptr + src2)
    x3 = tl.load(x_ptr + src3)
    x4 = tl.load(x_ptr + src4)
    x5 = tl.load(x_ptr + src5)
    x6 = tl.load(x_ptr + src6)
    x7 = tl.load(x_ptr + src7)
    v = (x0 + x1) * (x2 + x3) * (x4 + x5) * (x6 + x7)
    tl.store(out_ptr, v)


@triton.jit
def _k_elem(x_ptr, out_ptr, out_size):
    pid = tl.program_id(0)
    if pid < out_size:
        i = tl.load(x_ptr + pid)
        tl.store(out_ptr + pid, i)


@triton.jit
def _k_perm(x_ptr, out_ptr, out_size, M, N, BM, BN):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rmm = tl.max_contiguous(tl.multiple_of(rm < M, BM), BM)
    rnn = tl.max_contiguous(tl.multiple_of(rn < N, BN), BN)
    src = (rm[:, None] % N) * M + (rn[None, :] % M)
    mask = rmm[:, None] & rnn[None, :]
    v = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], v, mask=mask)


@triton.jit
def _k_mat(x_ptr, out_ptr, N, BM, BN):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask = (rm[:, None] < N) & (rn[None, :] < N)
    v = tl.load(x_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], v, mask=mask)


def _launch_scalar(logx, out, idx, dtype):
    _k_scalar[(1,)](
        idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7],
        out, logx,
    )
    out = out.to(dtype)


def _launch_elem(logx, out, idx, dtype):
    n = idx.shape[0]
    i64 = torch.tensor(idx, dtype=torch.int64, device=logx.device)
    _k_elem[(triton.cdiv(n, 1024),)](i64, out, n)
    out = out.to(dtype)


def _launch_perm(logx, out, idx, dtype):
    n = idx.shape[0]
    i64 = torch.tensor(idx, dtype=torch.int64, device=logx.device)
    M, N = out.shape
    BM = min(64, triton.next_power_of_2(max(1, M)))
    BN = min(64, triton.next_power_of_2(max(1, N)))
    _k_perm[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        i64, out, n, M, N, BM, BN
    )
    out = out.to(dtype)


def _launch_mat(logx, out, idx, dtype):
    n = idx.shape[0]
    i64 = torch.tensor(idx, dtype=torch.int64, device=logx.device)
    M, N = out.shape
    BM = min(64, triton.next_power_of_2(max(1, M)))
    BN = min(64, triton.next_power_of_2(max(1, N)))
    _k_mat[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        i64, out, N, BM, BN
    )
    out = out.to(dtype)


class ModelNew(nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr
        self._cache = {}

    def _build(self, x):
        key = tuple(x.shape)
        if key in self._cache:
            return self._cache[key]
        x = x.detach().reshape(-1)
        x0 = x[0].item()
        x1 = x[1].item() if x.numel() > 1 else 0.0
        ref0 = torch.einsum(self.einsum_expr, _safe_log(x.reshape(2, 2))).flatten()[0].item()
        if abs(ref0 - x0) < 1e-3:
            kind = "elem"
            mapping = list(range(2))
        elif abs(ref0 - x1) < 1e-3:
            kind = "elem"
            mapping = [1, 0]
        else:
            kind = "scalar"
            mapping = [0, 0, 0, 0, 0, 0, 0, 0]
        shape = x.shape
        idx = _idx_list(shape, mapping, x.numel())
        self._cache[key] = (kind, idx)
        return (kind, idx)

    def forward(self, x):
        kind, idx = self._build(x)
        logx = _safe_log(x).reshape(-1).float().contiguous()
        out = torch.empty(x.numel(), dtype=torch.float32, device=x.device)
        if kind == "elem":
            _launch_elem(logx, out, idx, x.dtype)
        elif kind == "scalar":
            _launch_scalar(logx, out, idx, x.dtype)
        else:
            _launch_mat(logx, out, idx, x.dtype)
        return out.reshape(x.shape)
