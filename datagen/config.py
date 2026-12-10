"""
config.py - every fixed choice of the study in one place.

Units: chord c = 1, free-stream speed U_inf = 1, so Re = 1 / nu and OpenFOAM's kinematic pressure is
already the nondimensional pressure (C_p = 2 p).
"""

# ---- airfoils -------------------------------------------------------------------------------------
SEED = 20261123          # master seed: the same seed always gives the same 400 airfoils and splits
BATCH_SIZE = 100         # airfoils simulated per batch
N_BATCHES = 4            # batch 0 = afl_000-099, batch 1 = afl_100-199, ... (the pool is fixed at 400)
N_AIRFOILS = BATCH_SIZE * N_BATCHES
OUTLINE_POINTS = 101     # points per surface -> 200-point closed outline, cosine spacing

# NACA 4-digit box, filled by a sliced Latin hypercube: every batch of 100 is a Latin hypercube on its
# own, and the 400 together are one too - so each added batch fills the gaps the earlier ones left
CAMBER = (0.00, 0.06)    # max camber m (fraction of chord)
CAMBER_POS = (0.20, 0.60)  # position p of max camber
THICKNESS = (0.06, 0.18)  # max thickness t

# split by airfoil, 60/20/20 inside every batch, stratified on 3 x 3 bins of thickness and camber: the
# batch's airfoils are ordered bin by bin (random order inside a bin) and dealt this repeating pattern,
# which gives exactly 60/20/20 per batch (240/80/80 for all 4)
SPLIT_PATTERN = ("train", "train", "val", "train", "test")
STRAT_BINS = 3

# ---- cases ----------------------------------------------------------------------------------------
ALPHAS_DEG = (-4, -2, 0, 2, 4, 6, 8, 10, 12)          # every airfoil, every split
RE_TRAIN = (100, 200, 400, 600, 800)
RE_HELDOUT = (150, 350, 500, 700, 900, 1000)
RE_BY_SPLIT = {"train": RE_TRAIN, "val": RE_HELDOUT, "test": RE_HELDOUT}
# per batch: 60 x 9 x 5 + 40 x 9 x 6 = 2700 + 2160 = 4860 runs; all 4 batches: 19,440 runs

# optional random-Re mode for batches 1-3 (--random-re): no train/val/test split; every airfoil gets
# N_RANDOM_RE Reynolds numbers drawn at random in [RE_RANDOM_MIN, RE_RANDOM_MAX], one per equal-width
# band so each airfoil spans the range (seeded by the airfoil, so reruns resume), all 9 angles each.
# Batch 0 always keeps the fixed-Re 60/20/20 design above.
RE_RANDOM_MIN, RE_RANDOM_MAX = 100, 1000
N_RANDOM_RE = 5          # per airfoil -> 100 x 9 x 5 = 4500 runs per random-Re batch
RANDOM_RE_BATCHES = (1, 2, 3)

# ---- flow domain and mesh -------------------------------------------------------------------------
# 5c upstream of the leading edge, 10c downstream of the trailing edge, 5c above and below.
# The airfoil is fixed; the free stream turns with alpha, so one mesh serves all angles and Re.
DOMAIN = ((-5.0, 11.0), (-5.0, 5.0))
DZ = 0.05                # thickness of the one-cell 2D slab (front/back faces "empty")
MESH_FINE = 64.0         # cells per chord around the airfoil and in the near wake
MESH_FAR = 4.0           # cells per chord at the outer boundary
WAKE_LENGTH = 2.5        # chords of fine mesh behind the trailing edge
# mesh-convergence study: these factors scale MESH_FINE and MESH_FAR
MESH_LEVELS = {"coarse": 0.75, "medium": 1.0, "fine": 1.5}
MESH_STUDY_AIRFOILS = 10                              # taken from the selected batch (default batch 0)
MESH_STUDY_CASE = (12, 1000)                          # (alpha, Re)

# ---- steady solve ---------------------------------------------------------------------------------
MAX_ITER = 10000         # SIMPLE iterations before a run counts as not converged
RESIDUAL_TOL = 1e-6      # U and p initial residuals
WRITE_EVERY = 200        # iterations between field reads (force history for the settle check)
FORCE_WINDOW = 0.2       # settle check over the last 20 % of the iterations ...
FORCE_TOL = 1e-3         # ... C_l and C_d may move by at most this much

# ---- transient fallback for runs that do not settle (vortex shedding) -----------------------------
TRANSIENT = True         # False: drop unsteady runs instead (recorded as "dropped")
T_TRANSIENT = 60.0       # pimpleFoam from the last steady iterate, to t = 60 ...
T_AVERAGE_FROM = 30.0    # ... time-averaged over t = 30 - 60 (several shedding cycles)
TRANSIENT_WRITE_DT = 0.1
MAX_CO = 0.9

# ---- sensors (Stage 2) ----------------------------------------------------------------------------
N_SENSORS = 25           # one per equal-area region (equal-area power diagram)
SENSOR_SAMPLES = 200000  # lattice points over the fluid; each stands for an equal piece of area
AREA_TOL = 0.01          # every region within 1 % of 1/25 of the fluid area
D_MIN = 1.0              # minimum distance between sensors
CLEAR_OUT = 0.5          # minimum distance from the outer boundary
CLEAR_WALL = 0.1         # minimum distance from the airfoil surface
MAX_REJECTS = 1000       # draws in one region before the layout restarts with the next seed
N_LAYOUTS = 5            # layout 0 is the default; 1-4 are the sensitivity layouts (experiment E1)
NOISE_LEVELS = (0.0, 0.01, 0.05)   # sigma = level x std of that signal over the 25 sensors
DEFAULT_NOISE = 0.01
SURFACE_POINTS = 2000    # points on the airfoil outline (with normals) for the PINN wall loss

# ---- quick mode (pipeline test only: coarse mesh, few cases, short runs) ----------------------------
QUICK = dict(fine=24.0, far=3.0, max_iter=400, write_every=50, alphas=(0, 12), n_re=2,
             t_transient=2.0, t_average_from=1.0, sensor_samples=30000)
