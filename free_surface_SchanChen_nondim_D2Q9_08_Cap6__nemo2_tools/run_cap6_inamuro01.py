"""
First server run of free_surface_SchanChen_nondim_D2Q9_08_Cap6.py after it was brought in line with the paper (D2Q9 form):
first derivative 1/(6 dx) with shift -c, Laplacian once (1/(3 dx^2)), no clipping of phi, tau_f = 1, Kf = 0.5, bounce-back corner rolls on the full row, wall rule for div_u after the damping block, Neumann pressure at the left / right walls.
Question of the run: does the Inamuro Cahn-Hilliard model alone (the Zhang surface-tension force, the Zhang wall condition and the Zhang wetting code are removed from the script; plain bounce-back walls) form a meniscus in the closed capillary box?
The script itself is not edited; this runner writes patched COPIES that differ from the template only by:
  - matplotlib backend Agg (no display on NEMO2), ADD_METRICS False
  - lattice / interface / tolerance / iterations of the variant:
      a  N100, xi 4, vf_W 4, epsilon_cutoff 1e-6, 40,000 iterations   (the settings of the earlier N100 Cap102 sweeps)
      b  N300, xi 6, vf_W 6, epsilon_cutoff 1e-4, 12,001 iterations   (the lattice and interface settings of the script itself)
  - an output hook at the end of each iteration: <OUT_DIR>/<name>_it<iteration>.npz (phi, p, u, rho after that iteration's pressure correction) at iterations 0..900 every 100 and then every 500,
    and one line per dump in <OUT_DIR>/<name>_stats.csv: iteration, ph_iter, n_stall (pressure solver stalls so far), sum_phi, max|u|, phi_min, phi_max
  - a final dump and a clean exit after the main loop (the dashboard code after the loop is skipped)

    python run_cap6_inamuro01.py prepare     writes and compiles cap6a_N100.py, cap6b_N300.py and cap6_results01/runs.txt (one run name per line)
"""
import os
import subprocess
import sys

TEMPLATE = "free_surface_SchanChen_nondim_D2Q9_08_Cap6.py"
OUT_DIR = "cap6_results01"
VARIANTS = {
    "a": dict(cells=100, xi=4, w=4, eps="1e-6", iterations=40000),
    "b": dict(cells=300, xi=6, w=6, eps="1e-4", iterations=12001),
}

HEADER = '''
_STATS = [0]
STATS_CSV = '%(out)s/%(name)s_stats.csv'
with open(STATS_CSV, 'w') as _fh:
    _fh.write('iteration,ph_iter,n_stall,sum_phi,max_abs_u,phi_min,phi_max\\n')
def _dump(_it):
    np.savez('%(out)s/%(name)s_it%%d.npz' %% _it, phi=_phi, p=_p0, u=u_ckl, rho=rho)
    _in = _phi[1:Xn+1, 1:Yn+1]
    with open(STATS_CSV, 'a') as _fh:
        _fh.write('%%d,%%d,%%d,%%.8f,%%.6e,%%.6f,%%.6f\\n' %% (_it, ph_iter, _STATS[0], _in.sum(), np.max(np.abs(u_ckl)), _in.min(), _in.max()))
'''

HOOK = '''    if iteration %% 500 == 0 or (iteration < 1000 and iteration %% 100 == 0):
        _dump(iteration)
'''

AFTER = '''_dump(iteration)
raise SystemExit(0)
'''

STALL_LINE = "        debug_log('WARN', 'ph stalled at global %d, eps=%.3e, using approx p', iteration, np.max(epsilon))\n"


def make_copy(variant):
    v = VARIANTS[variant]
    name = "cap6%s_N%d" % (variant, v["cells"])
    text = open(TEMPLATE, encoding="utf-8").read().replace("\r\n", "\n")

    def replace_once(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise SystemExit("template changed, cannot find exactly once: %r (found %d)" % (old, text.count(old)))
        text = text.replace(old, new)

    replace_once("matplotlib.use('TkAgg')", "matplotlib.use('Agg')")
    replace_once("DEFAULT_D_ND = 300\n", "DEFAULT_D_ND = %d\n" % v["cells"])
    replace_once("CORE_TOTAL_ITERATIONS: int = 12001\n", "CORE_TOTAL_ITERATIONS: int = %d\n" % v["iterations"])
    replace_once("ADD_METRICS = True\n", "ADD_METRICS = False\n")
    replace_once("    xi = 6, #4, previously was 6    \n", "    xi = %d,\n" % v["xi"])
    replace_once("    vf_W = 6, #was 6\n", "    vf_W = %d,\n" % v["w"])
    replace_once("    epsilon_cutoff=1e-4,\n    #make xi and vf_W the same\n", "    epsilon_cutoff=%s,\n    #make xi and vf_W the same\n" % v["eps"])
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
    for variant in VARIANTS:
        name, fname = make_copy(variant)
        subprocess.check_call([sys.executable, "-m", "py_compile", fname])
        names.append(name)
    with open(OUT_DIR + "/runs.txt", "w") as fh:
        fh.write("\n".join(names) + "\n")
    print("prepared %d copies" % len(names))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "prepare":
        raise SystemExit("usage: python run_cap6_inamuro01.py prepare")
    prepare()
