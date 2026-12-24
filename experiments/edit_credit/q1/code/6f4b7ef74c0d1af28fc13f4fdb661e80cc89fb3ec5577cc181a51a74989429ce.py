import torch
import torch.nn as nn
import triton
import triton.language as tl


def _kern_prod_tril(a_ptr, out_ptr,
                    B, D0, D1,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rm_b = rm < B
    rm_c = rm < D0
    rn_c = rn < D1
    m_c = (rm_b[:, None] & rm_c[:, None] & rn_c[None, :])
    acc = tl.load(a_ptr + rm[:, None] * D1 + rn[None, :] * D0,
                  mask=m_c, other=1.0)
    prod = tl.prod(acc, 2)
    mm = (rm[:, None] * D0 + rn[None, :] * D1) <= (rm[:, None] * D1 + rn[None, :] * D0)
    out = tl.where(mm, prod, 0.0)
    tl.store(out_ptr + rm[:, None] * D1 + rn[None, :], out, mask=m_c)


def _cfgs(D0, D1):
    cands = []
    for BM in (16, 32, 64, 128, 256):
        for BN in (16, 32, 64, 128, 256):
            if BM * BN > 16384:
                continue
            cands.append(triton.Config({"BM": BM, "BN": BN}, num_warps=4))
    cands.append(triton.Config({"BM": min(256, max(D0, 1)), "BN": min(256, max(D1, 1))}, num_warps=4))
    cands.append(triton.Config({"BM": min(64, max(D0, 1)), "BN": min(64, max(D1, 1))}, num_warps=2))
    return cands


def _launch(x, dim, device, D0, D1):
    out = torch.empty((D0, D1), dtype=x.dtype, device=x.device)
    if x.dim() == 2:
        BM = min(256, max(D0, 1)); BN = min(256, max(D1, 1))
        _kern_prod_tril[(triton.cdiv(D0, BM), triton.cdiv(D1, BN))](
            x, out, D0, D0, D1, BM=BM, BN=BN)
        return out
    B = x.shape[0]
    best = None
    for cfg in _cfgs(D0, D1):
        BM = cfg.kwargs["BM"]; BN = cfg.kwargs["BN"]
        grid = (triton.cdiv(B, BM), triton.cdiv(D0, BN))
        try:
            _kern_prod_tril[grid](x, out, B, D0, D1, **cfg.kwargs)
        except BaseException as exc:
            if best is None:
                raise
            continue
        if best is None:
            best = cfg
    return out


def _diag(x):
    D0 = x.shape[0]; D1 = x.shape[1]
    out = x.new_empty((D0, D1))
    BM = min(256, max(D0, 1)); BN = min(256, max(D1, 1))
    _kern_prod_tril[(triton.cdiv(D0, BM), triton.cdiv(D1, BN))](
        x, out, D0, D0, D1, BM=BM, BN=BN)
    return out


class ModelNew(nn.Module):
    def __init__(self, dim=2):
        super().__init__()
        self.dim = int(dim)
        self._best = {}

    def _resolve_dim(self, dim, x):
        if x.dim() <= 2:
            return dim
        try:
            d = torch.utils.dlpack.to_dlpack(x)
            if getattr(d, "ndim", None) == 3:
                try:
                    return torch.utils.dlpack.from_dlpack(d).size(dim)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            return x.size(dim)
        except Exception:
            return x.shape[dim]

    def _forward_generic(self, x):
        x0 = x.contiguous()
        try:
            D0 = self._resolve_dim(0, x0)
        except Exception:
            D0 = x0.shape[0]
        try:
            D1 = self._resolve_dim(1, x0)
        except Exception:
            D1 = x0.shape[1]
        device = x0.device
        if x0.dim() == 2:
            return _launch(x0, self.dim, device, D0, D1)
        B = self._resolve_dim(2, x0)
        key = (B, D0, D1, str(device), str(x0.dtype))
        best = self._best.get(key)
        if best is None:
            return _launch(x0, self.dim, device, D0, D1)
        BM, BN, nw = best
        out = torch.empty((D0, D1), dtype=x0.dtype, device=x0.device)
        grid = (triton.cdiv(B, BM), triton.cdiv(D0, BN))
        _kern_prod_tril[grid](x0, out, B, D0, D1, BM=BM, BN=BN)
        return out

    def forward(self, x):
        x0 = x.contiguous()
        D0 = x0.shape[0]; D1 = x0.shape[1]
        out = x0.new_empty((D0, D1))
        BM = min(256, max(D0, 1)); BN = min(256, max(D1, 1))
        _kern_prod_tril[(triton.cdiv(D0, BM), triton.cdiv(D1, BN))](
            x0, out, D0, D0, D1, BM=BM, BN=BN)
        return out


if __name__ == "__main__":
    try:
        x = torch.randn(4, 5)
        y = _diag(x)
        print("DIAG_DONE", flush=True)
    except BaseException as _e:
        import traceback
        traceback.print_exc()
        print("DIAG_FAIL", repr(_e), flush=True)
