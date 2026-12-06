"""
Parameter test on the cleaned Cap6 (Inamuro Cahn-Hilliard model alone, closed 2D box, plain bounce-back walls): which parameter sets the wall-side rise of the interface?
One parameter at a time around the base case (N100, xi 5, Kf 0.5, tau_f 1.0, pressure tolerance epsilon_cutoff 1e-6, 40,000 iterations):
  base        xi 5   Kf 0.5   tau_f 1.0   eps 1e-6
  xi2p5, xi8                       initial interface width xi (the xi = ... line of the CAPILLARY_PROOF case; the script now passes fc.xi to init_horizontal_phi)
  kf0p25, kf1                      Kf
  tau0p8, tau1p5, tau2p0           tau_f
  eps1e-4, eps1e-5, eps1e-7        pressure tolerance epsilon_cutoff
The script itself is not edited; this runner writes patched COPIES that differ from the template only by:
  - matplotlib backend Agg, ADD_METRICS False, DEFAULT_D_ND 100, 40,000 iterations
  - the variant's parameter values (see above)
  - an output hook at the end of each iteration:
      <OUT_DIR>/<name>_stats.csv, one line every 500 iterations:
        iteration, ph_iter, n_stall, sum_phi, max_abs_u, phi_min, phi_max,
        h_x3 (interface height at x = 3), h_centre, h_mean, h_wall_lift (h_x3 - h_centre), width_centre (10-90 % width of the interface at the centre column)
        (interface height = where phi crosses 0.0535, searched in y = 1 .. N-5)
      <OUT_DIR>/<name>_it<iteration>.npz (phi, p, u, rho) at iterations 0, 10,000, 20,000 and 40,000
  - a final dump and a clean exit after the main loop

    python run_cap6_partest01.py prepare     writes and compiles the copies cap6p_<tag>.py and cap6_partest01/runs.txt (one run name per line)
"""
import os
import subprocess
import sys

TEMPLATE = "free_surface_SchanChen_nondim_D2Q9_08_Cap6.py"
OUT_DIR = "cap6_partest01"
CELLS, ITERATIONS = 100, 40000
BASE = dict(xi=5.0, Kf="0.5", tau_f="1.0", eps="1e-6")
VARIANTS = {
    "base": {},
    "xi2p5": dict(xi=2.5), "xi8": dict(xi=8.0),
    "kf0p25": dict(Kf="0.25"), "kf1": dict(Kf="1.0"),
    "tau0p8": dict(tau_f="0.8"), "tau1p5": dict(tau_f="1.5"), "tau2p0": dict(tau_f="2.0"),
    "eps1e-4": dict(eps="1e-4"), "eps1e-5": dict(eps="1e-5"), "eps1e-7": dict(eps="1e-7"),
}

HEADER = '''
_STATS = [0]
STATS_CSV = '%(out)s/%(name)s_stats.csv'
with open(STATS_CSV, 'w') as _fh:
    _fh.write('iteration,ph_iter,n_stall,sum_phi,max_abs_u,phi_min,phi_max,h_x3,h_centre,h_mean,h_wall_lift,width_centre\\n')
_LVL = 0.5 * (fc.phi_star_G + fc.phi_star_L)
def _hcol(col):
    idx = np.where(col > _LVL)[0]
    if len(idx) == 0:
        return float('nan')
    j = idx.max()
    if j == len(col) - 1:
        return float(len(col))
    return (j + 1) + (col[j] - _LVL) / (col[j] - col[j + 1])
def _cross(col, level):
    f = (col - fc.phi_star_G) / (fc.phi_star_L - fc.phi_star_G)
    j = np.where((f[:-1] >= level) & (f[1:] < level))[0]
    if len(j) == 0:
        return float('nan')
    j = j[-1]
    return (j + 1) + (f[j] - level) / (f[j] - f[j + 1])
def _stats(_it):
    _in = _phi[1:Xn+1, 1:Yn+1]
    _hs = np.array([_hcol(_phi[x, 1:Yn-4]) for x in range(1, Xn + 1)])
    _hc = 0.5 * (_hs[Xn // 2 - 1] + _hs[Xn // 2])
    _w = _cross(_phi[Xn // 2, 1:Yn-4], 0.1) - _cross(_phi[Xn // 2, 1:Yn-4], 0.9)
    with open(STATS_CSV, 'a') as _fh:
        _fh.write('%%d,%%d,%%d,%%.8f,%%.6e,%%.6f,%%.6f,%%.4f,%%.4f,%%.4f,%%.4f,%%.3f\\n' %% (_it, ph_iter, _STATS[0], _in.sum(), np.max(np.abs(u_ckl)), _in.min(), _in.max(), _hs[2], _hc, np.nanmean(_hs), _hs[2] - _hc, _w))
def _dump(_it):
    np.savez('%(out)s/%(name)s_it%%d.npz' %% _it, phi=_phi, p=_p0, u=u_ckl, rho=rho)
'''

HOOK = '''    if iteration %% 500 == 0:
        _stats(iteration)
    if iteration in (0, 10000, 20000, 40000):
        _dump(iteration)
'''

AFTER = '''_stats(iteration)
_dump(iteration)
raise SystemExit(0)
'''

STALL_LINE = "        debug_log('WARN', 'ph stalled at global %d, eps=%.3e, using approx p', iteration, np.max(epsilon))\n"


def make_copy(tag):
    v = dict(BASE)
    v.update(VARIANTS[tag])
    name = "cap6p_" + tag
    text = open(TEMPLATE, encoding="utf-8").read().replace("\r\n", "\n")

    def replace_once(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise SystemExit("template changed, cannot find exactly once: %r (found %d)" % (old, text.count(old)))
        text = text.replace(old, new)

    replace_once("matplotlib.use('TkAgg')", "matplotlib.use('Agg')")
    replace_once("DEFAULT_D_ND = 300\n", "DEFAULT_D_ND = %d\n" % CELLS)
    replace_once("CORE_TOTAL_ITERATIONS: int = 12001\n", "CORE_TOTAL_ITERATIONS: int = %d\n" % ITERATIONS)
    replace_once("ADD_METRICS = True\n", "ADD_METRICS = False\n")
    replace_once("    tau_f=1.0, tau_g=1.0,\n    Kf=0.5, Kg=1e-6 * n_dx**2,\n    epsilon_cutoff=1e-4,\n",
                 "    tau_f=%s, tau_g=1.0,\n    Kf=%s, Kg=1e-6 * n_dx**2,\n    epsilon_cutoff=%s,\n" % (v["tau_f"], v["Kf"], v["eps"]))
    replace_once("    xi = 6, #4, previously was 6    \n", "    xi = %r,\n" % v["xi"])
    replace_once(STALL_LINE, STALL_LINE + "        _STATS[0] += 1\n")
    header = HEADER % dict(out=OUT_DIR, name=name)
    replace_once("while iteration < fc.TOTAL_ITERATIONS:\n", header + "while iteration < fc.TOTAL_ITERATIONS:\n")
    replace_once("    u_ckl = -gradient_p(p)*n_dt/(rho*Sh) + u_ckl_star\n", "    u_ckl = -gradient_p(p)*n_dt/(rho*Sh) + u_ckl_star\n" + HOOK % ())
    replace_once("end = time.perf_counter()\n", AFTER + "end = time.perf_counter()\n")
    fname = name + ".py"
    open(fname, "w", encoding="utf-8").write(text)
    return name, fname


def prepare():
    os.makedirs(OUT_DIR, exist_ok=True)
    names = []
    for tag in VARIANTS:
        name, fname = make_copy(tag)
        subprocess.check_call([sys.executable, "-m", "py_compile", fname])
        names.append(name)
    with open(OUT_DIR + "/runs.txt", "w") as fh:
        fh.write("\n".join(names) + "\n")
    print("prepared %d copies" % len(names))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "prepare":
        raise SystemExit("usage: python run_cap6_partest01.py prepare")
    prepare()
