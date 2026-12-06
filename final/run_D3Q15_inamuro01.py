"""
First server run of the D3Q15 Inamuro et al. (2004) script free_surface_SchanChen_nondim_D3Q15_1.py after it was brought in line with the paper
(F_1 = -7/3 Eq. 8, first derivative Eq. 12, Laplacian Eq. 13, G_ab(rho) and the double sum of the tau_g term in Eq. 7, bounce-back at the y and z walls, tau_f = 1, kappa_f = 0.5).
The script itself is not edited; this runner writes a patched COPY (d3q15_inamuro01.py) that differs from the template only by:
  - an output hook at the end of every iteration: a line in <OUT_DIR>/progress.csv every 100 iterations
        (iteration, ph_iter, max_eps, sum_phi over the interior, max|u|, phi_min, phi_max, rho_min, rho_max, elapsed_s)
    and <OUT_DIR>/d3q15_inamuro01_it<iteration>.npz (phi, p, u, rho as float32, with ghost layers) at iterations 0, 100, 200, 500 and every 1000
  - the import of vtk_data_dump is replaced by VTKDataDumper = None (no vtk module on NEMO2; DUMP_TO_VTK is False)
  - a final dump and a clean exit after the main loop (the dashboard code after the loop is skipped: its density_profiles call fails on 3D slices)
Everything else (case, lattice 200 x 50 x 50, 48,004 iterations, parameters) is the template as it is.

    python run_D3Q15_inamuro01.py prepare       writes and compiles d3q15_inamuro01.py and creates d3q15_results01/
"""
import os
import subprocess
import sys

TEMPLATE = "free_surface_SchanChen_nondim_D3Q15_1.py"
OUT_DIR = "d3q15_results01"
NAME = "d3q15_inamuro01"

HEADER = '''
import time as _time
_T0 = _time.perf_counter()
_PROGRESS = '%(out)s/progress.csv'
with open(_PROGRESS, 'w') as _fh:
    _fh.write('iteration,ph_iter,max_eps,sum_phi,max_abs_u,phi_min,phi_max,rho_min,rho_max,elapsed_s\\n')
def _dump(_it):
    np.savez('%(out)s/%(name)s_it%%d.npz' %% _it, phi=_phi.astype(np.float32), p=_p0.astype(np.float32), u=u_ckl.astype(np.float32), rho=rho.astype(np.float32))
'''

HOOK = '''    if iteration %% 100 == 0:
        _in = _phi[1:Xn+1, 1:Yn+1, 1:Zn+1]
        with open(_PROGRESS, 'a') as _fh:
            _fh.write('%%d,%%d,%%.6e,%%.10f,%%.6e,%%.6f,%%.6f,%%.4f,%%.4f,%%.1f\\n' %% (iteration, ph_iter, max_eps, _in.sum(), np.max(np.abs(u_ckl)), _in.min(), _in.max(), rho.min(), rho.max(), _time.perf_counter() - _T0))
    if iteration in (0, 100, 200, 500) or iteration %% 1000 == 0:
        _dump(iteration)
'''

AFTER = '''_dump(iteration)
raise SystemExit(0)
'''


def make_copy():
    text = open(TEMPLATE, encoding="utf-8").read().replace("\r\n", "\n")

    def replace_once(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise SystemExit("template changed, cannot find exactly once: %r (found %d)" % (old, text.count(old)))
        text = text.replace(old, new)

    if "from vtk_data_dump import VTKDataDumper\n" in text:  # only while the template still imports it
        replace_once("from vtk_data_dump import VTKDataDumper\n", "VTKDataDumper = None  # the lbm environment on NEMO2 has no vtk module; the script only uses it when DUMP_TO_VTK is True\n")
    header = HEADER % dict(out=OUT_DIR, name=NAME)
    replace_once("while iteration < TOTAL_ITERATIONS:\n", header + "while iteration < TOTAL_ITERATIONS:\n")
    replace_once("    ###################### Step 4: Advance time-step\n    iteration += 1\n",
                 HOOK % () + "    ###################### Step 4: Advance time-step\n    iteration += 1\n")
    replace_once("end = time.perf_counter()\ndiff = end - start\n", AFTER + "end = time.perf_counter()\ndiff = end - start\n")
    fname = NAME + ".py"
    open(fname, "w", encoding="utf-8").write(text)
    return fname


def prepare():
    os.makedirs(OUT_DIR, exist_ok=True)
    fname = make_copy()
    subprocess.check_call([sys.executable, "-m", "py_compile", fname])
    print("prepared", fname)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "prepare":
        raise SystemExit("usage: python run_D3Q15_inamuro01.py prepare")
    prepare()
