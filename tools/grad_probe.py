"""Gradient probe (experiment E3): first-order (BPTT through the world model) vs zeroth-order (antithetic Gaussian action
shifts, PPO-style) action gradients of imagined rollouts, per start state, and what the simulator confirms of each.

Input: a full checkpoint written by train.py --ckpt_full_at (probe_XXXXXX.pt: live policy, world model, critic). Start
states are collected in the simulator (nominal physics, the live policy with the training action noise for --lead steps
from the reference). Per start, at the training horizon H, in fp32 with TF32 off:

* g0: noise-free first-order action gradient (dJ / d shift, H x A; gradcap.py), G0 = ||g0|| and G0 / median: the band;
  G at the other --horizons;
* redraw test (training observation noise): g1, g2 from independent noise; worth = G2 cos(g1, g2) (Trust What Repeats,
  Eq. 3) and the first-order variance ||g1 - g2||^2 / 2;
* zeroth-order estimates (noise-free) for a stratified selection of starts (--per_band per band of G0 / median):
  for each --zo_sigma and each --zo_n (prefixes of one draw of max(--zo_n) pairs): cosine with g0, norm / G0, SNR
  ||g_hat||^2 / var, and the inverse-variance weight lam = var_fo / (var_fo + var_zo) an optimal mix would put on it;
* simulator check on the selected starts (TWR, Table I): the simulator is set to the start state and the policy is played
  for H steps with its actions shifted by +-eps u, u = g0 / G0 (first order) and u = the main zeroth-order direction,
  eps such that the largest element of eps u is --max_elem; two unshifted copies give the noise floor. Reported per
  direction: the world model's finite difference and the simulator's change, both as slopes (change / (2 eps)).
  TWR's trust = sim_fo / G0.

Output: one CSV row per start (--out) and a JSON with the settings and medians. tools/make_figures.py bins them.

Usage (GPU): PYTHONPATH=src uv run python tools/grad_probe.py --ckpt logs/e3_s0/probe_001000.pt --out results/e3_s0_1000.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=str, required=True, help="probe_XXXXXX.pt from train.py --ckpt_full_at")
parser.add_argument("--out", type=str, required=True, help="CSV path (a .json with the settings is written next to it)")
parser.add_argument("--candidates", type=int, default=16384, help="start states collected")
parser.add_argument("--envs", type=int, default=4096, help="simulator worlds (collection chunk; the check uses 6 per start)")
parser.add_argument("--lead", type=int, default=100, help="steps played from the reference before a start state")
parser.add_argument("--lead_noise", type=float, default=0.1, help="action noise during the lead (training: 0.1)")
parser.add_argument("--max_rounds", type=int, default=20, help="collection rounds at most (a weak policy falls often)")
parser.add_argument("--horizon", type=int, default=None, help="default: the run's --horizon")
parser.add_argument("--horizons", type=str, default="16,64", help="further horizons for G (first order only)")
parser.add_argument("--zo_n", type=str, default="64,256,1024", help="antithetic pairs (prefixes of one draw)")
parser.add_argument("--zo_sigma", type=str, default="0.05,0.1", help="std of the zeroth-order action shifts")
parser.add_argument("--zo_main", type=str, default="256,0.05", help="N,sigma of the zeroth-order direction checked in the simulator")
parser.add_argument("--per_band", type=int, default=200, help="starts per band of G0 / median for the zeroth-order and simulator parts")
parser.add_argument("--bands", type=str, default="0,1,3,10,30", help="lower band edges in batch medians (TWR Table I)")
parser.add_argument("--max_elem", type=float, default=0.05, help="largest element of a simulator-check shift (TWR: 0.05)")
parser.add_argument("--fo_chunk", type=int, default=512, help="starts per first-order backward pass")
parser.add_argument("--zo_chunk", type=int, default=32768, help="imagined rollouts per zeroth-order forward pass")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

import torch

import blinkmimic.networks as networks
from blinkmimic import gradcap
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, inv_dim
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Critic, Policy, WorldModel, policy_kwargs
from blinkmimic.objective import actor_objective
from blinkmimic.robot import get_robot
from blinkmimic.rotations import mat_to_quat

# measurements in full fp32 (training runs bf16 autocast for the MLPs)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
networks.AMP_DTYPE = None
torch.manual_seed(args.seed)
dev = "cuda:0"
t_start = time.time()

ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
assert all(k in ck for k in ("pi_live", "wm", "critic")), f"{args.ckpt}: not a full checkpoint (train.py --ckpt_full_at)"
a_ = ck["args"]
robot = get_robot(a_.get("robot", "g1"))
A = robot.num_joints
kin = Kinematics(robot, dev)
motion = MotionLib.from_dir(a_.get("motion_dir") or robot.motion_dir, robot, kin, dev)
layout = XiLayout(robot, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing)
if a_.get("noise_ref_ori") is not None:
    mdp.obs_noise[-6:] = a_["noise_ref_ori"]
assert not robot.sensing.stateful, "grad_probe: stateful sensing not supported"
if robot.name == "g1":
    mdp.feet = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    if a_.get("ref_contact_fix"):
        motion.set_ref_contact(mdp.feet)
K, HIST = a_["goal_frames"], a_["hist"]
H = args.horizon or a_["horizon"]
HORIZONS = sorted({H, *(int(x) for x in args.horizons.split(",") if x)})
GAMMA, W_CONTACT = a_["gamma"], a_.get("contact_reward", 0.0)
GOAL_DIM = motion.goal_dim(K)
widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
wm = WorldModel(A, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(a_["wm_hidden"]),
                structured=a_.get("wm_structured", False), dt=CONTROL_DT).to(dev)  # fmt: skip
pi = Policy(mdp.obs_dim, GOAL_DIM, A, hist=HIST, enc_hidden=widths(a_["enc_hidden"]), dec_hidden=widths(a_["dec_hidden"]),
            **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
critic = Critic(inv_dim(A) + mdp.critic_extra + GOAL_DIM).to(dev)
wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi_live"]), critic.load_state_dict(ck["critic"])
for m_ in (wm, pi, critic):
    m_.eval()
    for p in m_.parameters():
        p.requires_grad_(False)
it_ck = ck["iteration"]
del ck
env = TrackingSim(make_sim(robot), args.envs, robot, motion, mdp, dev, eval_mode=True, randomize=False, reset_noise=False)
ALL = torch.arange(env.N, device=dev)


# ------------------------------------------------------------------ start states: dict S (6-tuple), o, a_prev, f, xi, xi_n, g
def take(st, idx):
    return {k: (tuple(x[idx] for x in v) if k == "S" else v[idx]) for k, v in st.items()}


def tile(st, n):
    """All starts repeated n times, start fastest: entry r * len + j is start j (gradcap.replicate order)."""
    rep = lambda x: x.repeat(n, *[1] * (x.dim() - 1))  # noqa: E731
    return {k: (tuple(rep(x) for x in v) if k == "S" else rep(v)) for k, v in st.items()}


def cat(sts):
    return {k: (tuple(torch.cat([s[k][i] for s in sts]) for i in range(6)) if k == "S" else torch.cat([s[k] for s in sts])) for k in sts[0]}


def valid_frames(margin_after: int):
    m = motion
    fr = [torch.arange(int(m.clip_start[c]) + args.lead, int(m.clip_end[c]) - margin_after, device=dev) for c in range(len(m.names))]
    return torch.cat([f for f in fr if len(f) > 0])


@torch.no_grad()
def collect(n: int):
    """n start states played from the reference with the live policy (training action noise) for --lead steps."""
    frames, out = valid_frames(max(HORIZONS) + 2), []
    for _ in range(args.max_rounds):
        if sum(len(s["f"]) for s in out) >= n:
            break
        f_start = frames[torch.randint(len(frames), (env.N,), device=dev)]
        env.reset(ALL, f_start - args.lead)
        env.done_eval[:] = False
        env.failed_eval[:] = False
        hist = None
        for _ in range(args.lead):
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, HIST, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist, motion.goal(env.f, K))
            env.step(a + args.lead_noise * torch.randn_like(a))
        hist = torch.cat((hist[:, 1:], env.observe().unsqueeze(1)), 1)
        ok = ~env.failed_eval & ~env.done_eval
        S = tuple(x.clone() for x in env.state())
        st = {"S": S, "o": hist, "a_prev": env.a_prev.clone(), "f": env.f.clone(), "xi": env.xi.clone()}
        out.append(take(st, ok.nonzero().squeeze(-1)))
        print(f"collect: {int(ok.sum())}/{env.N} starts kept (lead {args.lead})", flush=True)
    got = sum(len(s["f"]) for s in out)
    if got < 64:
        raise SystemExit(f"only {got} starts survived the lead in {args.max_rounds} rounds: use a later checkpoint or a shorter --lead")
    st = take(cat(out), slice(0, n))
    st["xi_n"] = layout.normalize(st["xi"])
    st["g"] = motion.goal(st["f"], K)
    return st


# ------------------------------------------------------------------ imagination (train.py _imag_step + reward + bootstrap)
def imagine(st, da, u, h):
    """J (n,) of h imagined steps from the starts; da (h, n, A) action shifts or None; u (h, n, obs) noise draws or None."""
    S, o_hist, a_prev, f, xi, xi_n, g = st["S"], st["o"], st["a_prev"], st["f"], st["xi"], st["xi_n"], st["g"]
    rs, ds = [], []
    for t in range(h):
        a = pi(o_hist, g) if da is None else pi(o_hist, g) + da[t]
        S1 = wm.step(S, a, a_prev, xi_n)
        f1 = f + 1
        o1 = mdp.obs(S1, a, xi, f1)
        if u is not None:
            o1 = o1 + u[t] * mdp.obs_noise
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        rs.append(mdp.reward(S1, f1, a, a_prev, w_contact=W_CONTACT)), ds.append(mdp.soft_termination(S1, f1))
        S, a_prev, f, g = S1, a, f1, motion.goal(f1, K)
    v = critic(torch.cat((mdp.critic_features(S, f, xi_n), g), -1))
    return actor_objective(torch.stack(rs), torch.stack(ds), v, GAMMA)[0]


def fo_grads(st, h, noise: bool):
    """First-order action gradients (n, h, A) and J (n,), in chunks; noise: fresh training observation noise."""
    gs, Js = [], []
    n = len(st["f"])
    for i in range(0, n, args.fo_chunk):
        s = take(st, slice(i, i + args.fo_chunk))
        m = len(s["f"])
        u = None
        if noise:
            s = dict(s, o=s["o"] + (2 * torch.rand_like(s["o"]) - 1) * mdp.obs_noise)
            u = 2 * torch.rand(h, m, mdp.obs_dim, device=dev) - 1
        da = torch.zeros(h, m, A, device=dev, requires_grad=True)
        with torch.enable_grad():
            J = imagine(s, da, u, h)
            (g,) = torch.autograd.grad(J.sum(), da)
        gs.append(g.transpose(0, 1)), Js.append(J.detach())
    return torch.cat(gs), torch.cat(Js)


@torch.no_grad()
def zo_grads(st, h, n_list, sigma):
    """Noise-free zeroth-order estimates for every N in n_list (prefixes of one draw): {N: (g_hat (n, h, A), var (n,))}."""
    nmax = max(n_list)
    per = max(1, args.zo_chunk // (2 * nmax))
    res = {N: ([], []) for N in n_list}
    for i in range(0, len(st["f"]), per):
        s = take(st, slice(i, i + per))
        m = len(s["f"])
        eps = torch.randn(nmax, m, h, A, device=dev)
        Jp = imagine(tile(s, 2 * nmax), gradcap.antithetic_shifts(eps, sigma), None, h).view(2, nmax, m)
        for N in n_list:
            g_hat, terms = gradcap.zo_estimate(Jp[:, :N], eps[:N], sigma)
            res[N][0].append(g_hat), res[N][1].append(gradcap.zo_mean_variance(terms))
    return {N: (torch.cat(a), torch.cat(b)) for N, (a, b) in res.items()}


def step_size(u):
    """eps per start such that the largest element of eps u is --max_elem (u: (n, h, A))."""
    return args.max_elem / u.abs().amax((-2, -1)).clamp(min=1e-12)


@torch.no_grad()
def model_slopes(st, dirs, eps, h):
    """World model's finite-difference slope (J(+eps u) - J(-eps u)) / (2 eps), noise-free."""
    d = torch.cat((eps[:, None, None] * dirs, -eps[:, None, None] * dirs)).transpose(0, 1)  # (h, 2n, A): + then -
    J = imagine(tile(st, 2), d, None, h).view(2, -1)
    return (J[0] - J[1]) / (2 * eps)


# ------------------------------------------------------------------ simulator check
@torch.no_grad()
def write_states(ids, s):
    """Set worlds ids to the start states s (state, frame, previous action); nominal physics, no noise."""
    p, R, v, w, q, qd = s["S"]
    env.reset(ids, s["f"])
    pose = torch.cat((p + env.scene.env_origins[ids], mat_to_quat(R)), -1)
    env.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    env.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=ids)
    env.robot.write_joint_position_to_sim(q, env_ids=ids)
    env.robot.write_joint_velocity_to_sim(qd, env_ids=ids)
    env.robot.set_joint_position_target(q, env_ids=ids)
    env.a_prev[ids] = s["a_prev"]
    env.done_eval[ids] = False
    env.failed_eval[ids] = False


ROUNDTRIP = {}


@torch.no_grad()
def sim_returns(st, shifts, h):
    """Simulator objective J (C, n) of each start under each of the C shift sets (C, n, h, A), same objective as
    imagine() on the simulator's states (noise-free observations)."""
    C, n = shifts.shape[:2]
    per = env.N // C
    out = []
    for i in range(0, n, per):
        idx = torch.arange(i, min(i + per, n), device=dev)
        m = len(idx)
        pad = torch.cat((idx, idx[:1].expand(per - m)))  # every world gets a valid start
        fill = torch.zeros(env.N - C * per, dtype=torch.long, device=dev)  # worlds beyond C * per: copies of world 0
        sc = take(tile(take(st, pad), C), torch.cat((torch.arange(C * per, device=dev), fill)))  # world c * per + j: copy c of start j
        write_states(ALL, sc)
        env.refresh()
        if not ROUNDTRIP:  # the written state reads back (cf. tools/test_env.py)
            ROUNDTRIP.update({nm: float((x - y).abs().max()) for nm, x, y in zip("pRvwqQ", env.state(), sc["S"])})
            print(f"sim check: state round-trip max error {ROUNDTRIP}", flush=True)
        dsh = torch.cat((shifts[:, pad].flatten(0, 1), torch.zeros(len(fill), h, A, device=dev)))  # (N, h, A), like sc
        hist = sc["o"]
        rs, ds = [], []
        for t in range(h):
            if t > 0:
                hist = torch.cat((hist[:, 1:], env.observe().unsqueeze(1)), 1)
            a = pi(hist, motion.goal(env.f, K)) + dsh[:, t]
            a_before = env.a_prev.clone()
            env.step(a)
            S1, f1 = env.state(), env.f
            rs.append(mdp.reward(S1, f1, a, a_before, w_contact=W_CONTACT)), ds.append(mdp.soft_termination(S1, f1))
        S1, f1 = env.state(), env.f
        v = critic(torch.cat((mdp.critic_features(S1, f1, layout.normalize(env.xi)), motion.goal(f1, K)), -1))
        J = actor_objective(torch.stack(rs), torch.stack(ds), v, GAMMA)[0][: C * per].view(C, per)[:, :m]
        out.append(J)
    return torch.cat(out, 1)


# ------------------------------------------------------------------ main
st = collect(args.candidates)
n = len(st["f"])
print(f"{n} starts; horizon {H}; iteration {it_ck}", flush=True)
cols = {"iteration": torch.full((n,), it_ck), "f": st["f"].cpu()}
cols["clip"] = motion.clip_id[st["f"]].cpu()
cols["frame"] = (st["f"] - motion.clip_start[motion.clip_id[st["f"]]]).cpu()

g0, J0 = fo_grads(st, H, noise=False)
G0 = g0.square().sum((-2, -1)).sqrt()
med = G0.median()
cols.update(G=G0.cpu(), G_rel=(G0 / med).cpu(), J_wm=J0.cpu())
for h in HORIZONS:
    if h != H:
        gh, _ = fo_grads(st, h, noise=False)
        cols[f"G_h{h}"] = (gh.square().sum((-2, -1)).sqrt() / med).cpu()
        del gh
g1, _ = fo_grads(st, H, noise=True)
g2, _ = fo_grads(st, H, noise=True)
G1, G2 = g1.square().sum((-2, -1)).sqrt(), g2.square().sum((-2, -1)).sqrt()
cos12 = gradcap.cosine(g1, g2)
var_fo = (g1 - g2).square().sum((-2, -1)) / 2
cols.update(G1=G1.cpu(), G2=G2.cpu(), G1_rel=(G1 / G1.median()).cpu(), cos12=cos12.cpu(), worth_rel=(G2 * cos12 / G1.median()).cpu(),
            var_fo=var_fo.cpu())  # fmt: skip
del g1, g2

# stratified selection by band of G0 / median
edges = [float(x) for x in args.bands.split(",")] + [float("inf")]
band = torch.bucketize(G0 / med, torch.tensor(edges[1:-1], device=dev), right=True)
sel = []
for b in range(len(edges) - 1):
    ib = (band == b).nonzero().squeeze(-1)
    sel.append(ib[torch.randperm(len(ib), device=dev)[: args.per_band]])
sel = torch.cat(sel)
print("band sizes", [int((band == b).sum()) for b in range(len(edges) - 1)], "selected", len(sel), flush=True)
cols["band"] = band.cpu()
cols["selected"] = torch.zeros(n, dtype=torch.long).index_fill_(0, sel.cpu(), 1)
nan = lambda: torch.full((n,), float("nan"))  # noqa: E731
ss, g0s, G0s = take(st, sel), g0[sel], G0[sel]

n_list = [int(x) for x in args.zo_n.split(",")]
main_n, main_sig = args.zo_main.split(",")
main_n, main_sig = int(main_n), float(main_sig)
u_zo = None
for sig in (float(x) for x in args.zo_sigma.split(",")):
    zo = zo_grads(ss, H, n_list, sig)
    for N, (gh, var) in zo.items():
        tag = f"zo{N}_s{sig:g}"
        nrm2 = gh.square().sum((-2, -1))
        for key, val in ((f"{tag}_cos", gradcap.cosine(gh, g0s)), (f"{tag}_rel", nrm2.sqrt() / G0s), (f"{tag}_snr", nrm2 / var.clamp(min=1e-30)),
                         (f"{tag}_lam", var_fo[sel] / (var_fo[sel] + var).clamp(min=1e-30))):  # fmt: skip
            c = nan()
            c[sel.cpu()] = val.float().cpu()
            cols[key] = c
        if N == main_n and abs(sig - main_sig) < 1e-12:
            u_zo = gh / gh.square().sum((-2, -1), keepdim=True).sqrt().clamp(min=1e-30)
    del zo
assert u_zo is not None, f"--zo_main {args.zo_main} must be one of --zo_n x --zo_sigma"

# simulator check: copies [unshifted, unshifted, +FO, -FO, +ZO, -ZO]
u_fo = g0s / G0s[:, None, None]
e_fo, e_zo = step_size(u_fo), step_size(u_zo)
z = torch.zeros_like(u_fo)
shifts = torch.stack((z, z, e_fo[:, None, None] * u_fo, -e_fo[:, None, None] * u_fo, e_zo[:, None, None] * u_zo, -e_zo[:, None, None] * u_zo))
Js = sim_returns(ss, shifts, H)
res = {
    "eps_fo": e_fo, "fd_fo_rel": model_slopes(ss, u_fo, e_fo, H) / G0s, "sim_fo_rel": (Js[2] - Js[3]) / (2 * e_fo) / G0s,
    "eps_zo": e_zo, "fd_zo_rel": model_slopes(ss, u_zo, e_zo, H) / G0s, "sim_zo_rel": (Js[4] - Js[5]) / (2 * e_zo) / G0s,
    "pred_fo_on_zo_rel": (g0s * u_zo).sum((-2, -1)) / G0s, "floor_rel": (Js[0] - Js[1]).abs() / (2 * e_fo) / G0s,
    "J_sim": Js[0],
}  # fmt: skip
for key, val in res.items():
    c = nan()
    c[sel.cpu()] = val.float().cpu()
    cols[key] = c

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
keys = list(cols)
with open(args.out, "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(keys)
    for i in range(n):
        wr.writerow([f"{float(cols[k][i]):.6g}" if cols[k].is_floating_point() else int(cols[k][i]) for k in keys])
meta = {"ckpt": args.ckpt, "iteration": it_ck, "horizon": H, "median_G": float(med), "median_G1": float(G1.median()),
        "n": n, "selected": len(sel), "roundtrip": ROUNDTRIP, "args": vars(args), "minutes": (time.time() - t_start) / 60}  # fmt: skip
json.dump(meta, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=2)
print(f"wrote {args.out} ({n} rows) in {meta['minutes']:.1f} min", flush=True)
