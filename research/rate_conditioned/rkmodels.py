"""rkmodels.py : rate-response network for the 6-h TOMAS emulator (2026-11-30).
DNet(s, c20) -> D (B,82): the change of the normalised log state caused by the process rates, D = sum_p ln k_p * G_p(s, c16, ln k).
G = a PackTF trunk (same blocks as the students) with 4 output heads (chem, nucl, coag, cond). D is EXACTLY zero at k = 1 and linear in ln k near it;
the nonlinearity over two decades of k comes from G's own dependence on ln k (an input). Deployed as  student(s, c16) + DNet(s, c20):
at k = 1 the emulator IS the unmodified student (r7a), and the response net is not even evaluated.
Combo(base, dnet) wraps both with the students' (s, c20) signature for the offline evaluators."""
import sys, torch, torch.nn as nn
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train')
import simple_models as SM
NB = 40
class DNet(nn.Module):
    def __init__(s, d=256, nl=4, pack=4, heads=4, ff_mult=2):
        super().__init__(); s.pack = pack; s.nt = NB // pack
        s.tin = nn.Linear(2 * pack + 20 + 2, d); s.gin = nn.Linear(2 + 20 + 2, d); s.pos = nn.Parameter(torch.randn(s.nt + 1, d) * 0.02)
        s.blocks = nn.ModuleList([SM.Blk(d, heads, ff_mult * d) for _ in range(nl)]); s.norm = nn.LayerNorm(d)
        s.hb = nn.Linear(d, 2 * pack * 4); s.hg = nn.Linear(d, 2 * 4)
        for l in (s.hb, s.hg): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def sens(s, x, c20):
        """G (B,82,4): per-process sensitivities d(state)/d ln k_p (secant from k=1)"""
        B = x.shape[0]; p = s.pack; nk, mk, gas = x[:, :NB], x[:, NB:2 * NB], x[:, 2 * NB:]
        bt = torch.stack([nk.view(B, s.nt, p), mk.view(B, s.nt, p)], -1).reshape(B, s.nt, 2 * p)
        tok = torch.cat([bt, torch.cat([gas, c20], -1)[:, None].expand(B, s.nt, -1)], -1)
        t = torch.cat([s.tin(tok), s.gin(torch.cat([gas, c20, gas], -1))[:, None]], 1) + s.pos
        for b in s.blocks: t = b(t)
        t = s.norm(t); db = s.hb(t[:, :s.nt]).view(B, s.nt, p, 2, 4); dg = s.hg(t[:, s.nt]).view(B, 2, 4)
        return torch.cat([db[:, :, :, 0].reshape(B, NB, 4), db[:, :, :, 1].reshape(B, NB, 4), dg], 1)
    def forward(s, x, c20):
        return (s.sens(x, c20).float() * c20[:, None, 16:20].float()).sum(-1)
def canon_buffers(dev='cuda'):
    """(thrN, floorN, floorM) in NORMALISED log units per bin: a bin whose number is below the occupancy threshold NEPS = 1e-5 is 'empty'; canon() puts such a bin
    at the exact floors (N 1e-20, M 1e-30) the labels use for truly empty bins. Why: the response is ADDED in log space, and for an empty bin the base value is
    arbitrary (anything below NEPS means 'empty', the student returns e.g. e^-40 where the label has e^-69); a response that re-populates the bin would turn that
    arbitrary offset into a factor of e^29. Both the k=1 label (training) and the student's output (deployment) are canonicalised before the response is added."""
    sys.path.insert(0, '/data/tomas-emulator'); import evalcore as EC, math
    z = EC.norm.norm_state(torch.zeros(1, 82, device=dev)); o = EC.norm.norm_state(torch.ones(1, 82, device=dev)); a = (o - z)[0]; b = z[0]       # normalised = a * log + b
    return a[:40] * math.log(1e-5) + b[:40], a[:40] * math.log(1e-20) + b[:40], a[40:80] * math.log(1e-30) + b[40:80]
def canon(y, bufs):
    thrN, flN, flM = bufs; e = y[:, :40] < thrN
    return torch.cat([torch.where(e, flN.expand_as(e), y[:, :40]), torch.where(e, flM.expand_as(e), y[:, 40:80]), y[:, 80:]], 1)
class Combo(nn.Module):
    def __init__(s, base, dnet, bufs=None): super().__init__(); s.base = base; s.dnet = dnet; s.bufs = bufs
    def forward(s, x, c20):
        b = s.base(x, c20[:, :16]).float(); b = canon(b, s.bufs) if s.bufs is not None else b
        return b + s.dnet(x, c20)
def load(path, dev='cuda'):
    """any checkpoint used here -> module with forward(s, c20): 16-cond student (k ignored), 20-cond rate-conditioned student, or a combo file {'base': path, 'dnet': state_dict}"""
    if path.startswith('hybrid:'): return load_hybrid('/mnt/nvme_stage2/aide_sai_micro_ft/ckpt/r7a/final.pt', path[7:], dev)
    ck = torch.load(path, map_location=dev)
    if isinstance(ck, dict) and 'dnet' in ck:
        b = torch.load(ck['base'], map_location=dev); b = b.get('model', b); base = SM.PackTF(256, 4, 4, 4, 2).to(dev); base.load_state_dict(b)
        a = ck.get('args', {}); dn = DNet(a.get('d', 256), a.get('nl', 4)).to(dev); dn.load_state_dict(ck['dnet']); return Combo(base, dn, tuple(t.to(dev) for t in ck['canon']) if 'canon' in ck else None).eval()
    sd = ck.get('model', ck); nc = sd['tin.weight'].shape[1] - 10; net = SM.PackTF(256, 4, 4, 4, 2, n_cond=nc).to(dev); net.load_state_dict(sd)
    if nc == 20: return net.eval()
    class W16(nn.Module):
        def __init__(s, n): super().__init__(); s.n = n
        def forward(s, x, c20): return s.n(x, c20[:, :16])
    return W16(net).eval()

# ---- hybrid (2026-12-01): the design that survived the 5-day wide-rate box test ---------------------------------------------------------------------
# F = one rate-conditioned student (PackTF n_cond=20, direct prediction of the 6-h state at rates k). base = the unmodified student (r7a).
#   all k == 1                : base alone (deployment never builds this module then)
#   otherwise                 : y = F(s, c, k) + (1 - w) * mask * (base(s, c) - F(s, c, 1))
# w = smoothstep of m = max_p |ln k_p| from ln(1.5) to ln(4): near k = 1 the answer is base + [F(k) - F(1)] (continuous with the k = 1 emulator, small
# responses are differences of ONE network), far from 1 it is F(k) alone. mask = bins occupied (> NEPS) in BOTH base and F(1): the log-space correction is
# only meaningful there; in depleted bins the two k=1 answers can differ by many log units and adding that to a re-populated bin at rate k blew up the
# purely additive response net (boxw_an.py: slowed coagulation, x10-100 chemistry). Gas channels are always corrected.
import math
class Hybrid(nn.Module):
    def __init__(s, base, fnet, thrN, lo=math.log(1.5), hi=math.log(4.0)):
        super().__init__(); s.base = base; s.fnet = fnet; s.register_buffer('thrN', thrN.float()); s.lo = lo; s.hi = hi
    def forward(s, x, c20):
        lnk = c20[:, 16:20].float(); fk = s.fnet(x, c20).float()
        t = ((lnk.abs().max(1).values - s.lo) / (s.hi - s.lo)).clamp(0, 1); w = t * t * (3 - 2 * t)
        if bool((w >= 1).all()): return fk
        c1 = torch.cat([c20[:, :16], torch.zeros_like(c20[:, 16:20])], 1); f1 = s.fnet(x, c1).float(); b = s.base(x, c20[:, :16]).float()
        occ = ((b[:, :40] > s.thrN) & (f1[:, :40] > s.thrN)).float(); mask = torch.cat([occ, occ, torch.ones_like(b[:, 80:])], 1)
        return fk + (1 - w)[:, None] * mask * (b - f1)
def load_hybrid(base_path, f_path, dev='cuda'):
    b = torch.load(base_path, map_location=dev); b = b.get('model', b); base = SM.PackTF(256, 4, 4, 4, 2).to(dev); base.load_state_dict(b)
    f = torch.load(f_path, map_location=dev); f = f.get('model', f); fn = SM.PackTF(256, 4, 4, 4, 2, n_cond=20).to(dev); fn.load_state_dict(f)
    return Hybrid(base, fn, canon_buffers(dev)[0]).to(dev).eval()
