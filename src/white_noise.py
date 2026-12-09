# src/white_noise.py
"""
Final-state fidelity under global, additive white noise, by stochastic
trajectories. Spin basis, full 2^N space: the stochastic counterpart of
src/fidelity_robustness.py, with the same conventions (midpoint rule of
src/time_grid.py, Pauli normalization, operators of global_pauli_operators,
references of FidelityRobustness.reference_states).

Model
-----
    H_xi(t) = (1 - s(t)) H_D + s(t) H_P + xi(t) S^a,    S^a = sum_i sigma^a_i

    one xi(t) common to all the spins, one axis a per simulation, no
    normalization with N; white noise <xi(t) xi(t')> = Gamma delta(t - t'),
    Gamma in units of J (hbar = 1).

Discretization: xi is constant on every cell of the CONTROL grid (the one of
the schedule) and independent between cells,

    xi_n = sqrt(Gamma / dt) eta_n,    eta_n ~ N(0, 1)
    |psi_{n+1}> = exp(-i dt [(1 - s_n) H_D + s_n H_P + xi_n S^a]) |psi_n>

so the average over trajectories converges (weakly, first order in dt) to the
Lindblad equation

    d rho / dt = -i [H_0, rho] - (Gamma / 2) [S^a, [S^a, rho]].

For H_0 = 0 the average of one step is exactly the dephasing channel of the
Lindblad equation (Gaussian average of exp(-i c eta S^a)); the O(dt) error
comes only from [H_0, S^a] != 0.

Observables
-----------
Per trajectory, the population of |psi_xi(T)> in the references of
FidelityRobustness.reference_states ("ground_space", "ground_symmetric",
"final_state" = the NOISELESS final state of the same schedule and grid) and
in the sector Pi = prod_i sigma^x_i = +1. The fidelity with
rho = E[|psi_xi><psi_xi|] is linear in rho, so it is the mean of the
per-trajectory populations: no density matrix is ever built for the
trajectories.

Random numbers
--------------
eta of trajectory l comes from np.random.default_rng(SeedSequence(seed,
spawn_key=(l,))), i.e. the l-th child of SeedSequence(seed).spawn: the
trajectories are reproducible and independent of the batch size and of how
they are split among processes. The same eta are used for every Gamma, axis
and schedule on the same grid (common random numbers): xi = sqrt(Gamma / dt)
eta, so the curves are correlated and their differences have less variance.

Validation helpers (small N only, the density matrix has 4^N entries):
lindblad_final_density integrates the Lindblad equation on the same
midpoint grid; scheme_mean_density gives the EXACT average of the discrete
trajectory scheme (Gauss-Hermite quadrature over every eta_n), which isolates
the O(dt) discretization error from the statistical one.
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from tqdm import tqdm

from src.fidelity_robustness import (
    AXES,
    REFERENCES,
    FidelityRobustness,
    global_pauli_operators,
)
from src.time_grid import make_time_grids

# per-trajectory observables: the references of FidelityRobustness and the
# population of the Pi = +1 sector
OBSERVABLES = REFERENCES + ("pi_plus",)


def noise_operator(nqubits: int, axis: str):
    """S^a = sum_i sigma^a_i (full 2^N space, csr) for axis in {'x','y','z'}."""
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    operators, _ = global_pauli_operators(nqubits)
    return sp.csr_matrix(operators[AXES.index(axis)], dtype=complex)


def standard_normals(seed: int, first: int, last: int, nsteps: int) -> np.ndarray:
    """
    eta (last - first, nsteps) of the trajectories first..last-1: row l from
    default_rng(SeedSequence(seed, spawn_key=(l,))), the l-th child of
    SeedSequence(seed).spawn. Depends only on (seed, l, nsteps).
    """
    out = np.empty((last - first, nsteps))
    for row, l in enumerate(range(first, last)):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(l,)))
        out[row] = rng.standard_normal(nsteps)
    return out


def pi_plus_population(states) -> np.ndarray:
    """||P_+ psi||^2 with P_+ = (1 + Pi) / 2, Pi = prod_i sigma^x_i, which
    flips every qubit (component i <-> 2^N - 1 - i). states (..., 2^N)."""
    states = np.asarray(states)
    projected = (states + states[..., ::-1]) / 2
    return np.sum(np.abs(projected) ** 2, axis=-1)


def mean_and_sem(values, axis=-1):
    """Mean and standard error std / sqrt(L) (ddof = 1) along `axis`."""
    values = np.asarray(values)
    n = values.shape[axis]
    mean = values.mean(axis=axis)
    sem = values.std(axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, sem


class WhiteNoiseTrajectories:
    """
    Trajectories of one annealing evolution under global white noise along
    one axis.

    Parameters
    ----------
    nqubits            : number of qubits N
    driver_hamiltonian : sparse (2^N, 2^N), full space
    target_hamiltonian : sparse (2^N, 2^N), full space
    initial_state      : (2^N,) full-space |psi(0)>
    schedule_ctrl      : (nsteps,) s(t) on the CONTROL grid (cell midpoints)
    tf                 : total evolution time T
    axis               : 'x', 'y' or 'z', the axis of S^a
    batch_size         : trajectories propagated together (one expm_multiply
                         per step for all of them). None -> as many as keep
                         batch_size * 2^N <= 2^13 (fastest per trajectory for
                         N = 5..9: larger blocks fall out of cache, and
                         expm_multiply sizes its Taylor series by the largest
                         xi of the batch)
    verbose            : progress bars

    The references and the noiseless evolution are those of a
    FidelityRobustness built with the same arguments and operators=[S^a]
    (attribute `robustness`).
    """

    def __init__(
        self,
        nqubits,
        driver_hamiltonian,
        target_hamiltonian,
        initial_state,
        schedule_ctrl,
        tf,
        axis="x",
        batch_size=None,
        verbose=False,
    ):
        self.axis = axis
        self.noise_operator = noise_operator(nqubits, axis)
        # composition: checks of the arguments, grids, references, noiseless
        # final state and population all come from FidelityRobustness
        self.robustness = FidelityRobustness(
            nqubits,
            driver_hamiltonian,
            target_hamiltonian,
            initial_state,
            schedule_ctrl,
            tf,
            operators=[self.noise_operator],
            labels=[axis],
        )
        rob = self.robustness
        self.nqubits, self.dim = rob.nqubits, rob.dim
        self.tf, self.nsteps = rob.tf, rob.nsteps
        self.times, self.times_ctrl, self.dt = rob.times, rob.times_ctrl, rob.dt
        self.schedule_ctrl = rob.schedule_ctrl
        self.initial_state = rob.initial_state
        self.batch_size = (
            max(1, 2**13 // self.dim) if batch_size is None else max(int(batch_size), 1)
        )
        self.verbose = verbose

        self._pattern = self._common_pattern(
            [rob.driver_hamiltonian, rob.target_hamiltonian, self.noise_operator]
        )

    # ─────────────────────────────────────────────────────────────────────────
    def _common_pattern(self, operators):
        """
        The operators written on the union of their sparsity patterns, so a
        linear combination is a single data array on fixed indices (no sparse
        additions inside the time loop).

        Returns (indices, indptr, [data_k]) of one (2^N, 2^N) block, with the
        column indices sorted in every row.
        """
        dim = self.dim
        coos = [sp.coo_matrix(op) for op in operators]
        keys = [coo.row.astype(np.int64) * dim + coo.col for coo in coos]
        union = np.unique(np.concatenate(keys))
        datas = []
        for coo, key in zip(coos, keys):
            data = np.zeros(len(union), dtype=complex)
            # coo of a canonical csr has no duplicates; add.at is safe anyway
            np.add.at(data, np.searchsorted(union, key), coo.data)
            datas.append(data)
        rows, cols = np.divmod(union, dim)
        indptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=dim))))
        return cols, indptr, datas

    def _evolve_batch(self, xi):
        """
        |psi_xi(T)> for the rows of xi (B, nsteps), the noise amplitudes on the
        control grid, propagated together as the block-diagonal system
        1_B (x) H_0 + diag(xi[:, n]) (x) S^a. The generator is assembled once;
        only its data array changes from step to step.
        """
        n_batch, dim = xi.shape[0], self.dim
        cols, indptr, (d_driver, d_target, d_noise) = self._pattern
        nnz = len(cols)

        # block-diagonal pattern: B copies of the block, shifted
        indices = (cols[None, :] + dim * np.arange(n_batch)[:, None]).ravel()
        big_indptr = np.concatenate(
            [indptr[:-1] + nnz * b for b in range(n_batch)] + [[nnz * n_batch]]
        )
        g_driver = np.tile(-1j * self.dt * d_driver, n_batch)
        g_target = np.tile(-1j * self.dt * d_target, n_batch)
        g_noise = (-1j * self.dt * d_noise)[None, :]  # times xi[:, n] per block
        size = n_batch * dim

        x = np.tile(self.initial_state, n_batch)
        steps = range(self.nsteps)
        if self.verbose:
            steps = tqdm(steps, desc=f"Trajectories ({n_batch}), axis {self.axis}")
        for n in steps:
            s_n = self.schedule_ctrl[n]
            data = (1 - s_n) * g_driver + s_n * g_target
            data += (xi[:, n, None] * g_noise).ravel()
            generator = sp.csr_matrix((data, indices, big_indptr), shape=(size, size))
            x = expm_multiply(generator, x)
        return x.reshape(n_batch, dim)

    def noise_amplitudes(self, gamma, eta):
        """xi_n = sqrt(Gamma / dt) eta_n."""
        return np.sqrt(float(gamma) / self.dt) * np.asarray(eta, dtype=float)

    def final_states(self, xi):
        """|psi_xi(T)> for noise amplitudes xi (nsteps,) or (L, nsteps) on the
        control grid, in batches of batch_size. Returns (2^N,) or (L, 2^N)."""
        xi = np.asarray(xi, dtype=float)
        single = xi.ndim == 1
        xi = np.atleast_2d(xi)
        if xi.shape[1] != self.nsteps:
            raise ValueError(f"xi must have {self.nsteps} steps, got {xi.shape[1]}")
        states = np.zeros((len(xi), self.dim), dtype=complex)
        for first in range(0, len(xi), self.batch_size):
            last = first + self.batch_size
            states[first:last] = self._evolve_batch(xi[first:last])
        return states[0] if single else states

    # ── references (delegated) ───────────────────────────────────────────────
    def reference_states(self, reference="ground_space"):
        """See FidelityRobustness.reference_states ("final_state" is the
        noiseless final state of this schedule and grid)."""
        return self.robustness.reference_states(reference)

    def population(self, states, reference="ground_space"):
        """See FidelityRobustness.population."""
        return self.robustness.population(states, reference)

    def observables(self, states, references=REFERENCES):
        """{name: (L,)} populations of states (L, 2^N) in each reference and
        in the Pi = +1 sector ('pi_plus')."""
        out = {ref: np.atleast_1d(self.population(states, ref)) for ref in references}
        out["pi_plus"] = np.atleast_1d(pi_plus_population(states))
        return out

    def noiseless_observables(self, references=REFERENCES):
        """{name: float}: the same observables for the noiseless final state."""
        psi = self.reference_states("final_state")[0]
        return {k: float(v[0]) for k, v in self.observables(psi[None], references).items()}

    # ─────────────────────────────────────────────────────────────────────────
    def sample(self, gammas, n_trajectories, seed, references=REFERENCES):
        """
        Per-trajectory observables for every Gamma, with common random
        numbers: trajectory l uses the same eta (standard_normals(seed, ...))
        for every Gamma.

        Returns {name: (n_gammas, n_trajectories)} for the names of
        `observables`. Only populations are kept, never the states.
        """
        gammas = np.atleast_1d(np.asarray(gammas, dtype=float))
        out = {
            name: np.zeros((len(gammas), n_trajectories))
            for name in tuple(references) + ("pi_plus",)
        }
        for first in range(0, n_trajectories, self.batch_size):
            last = min(first + self.batch_size, n_trajectories)
            eta = standard_normals(seed, first, last, self.nsteps)
            for g, gamma in enumerate(gammas):
                states = self._evolve_batch(self.noise_amplitudes(gamma, eta))
                for name, values in self.observables(states, references).items():
                    out[name][g, first:last] = values
        return out


# ── density-matrix references for the validation (small N only) ──────────────
def _check_small(dim, max_qubits=8):
    if dim > 2**max_qubits:
        raise ValueError(
            f"density-matrix evolution needs 4^N entries; refusing N > {max_qubits}"
        )


def lindblad_superoperators(hamiltonian_driver, hamiltonian_target, noise_op):
    """
    Superoperators (L_D, L_P, D) on row-major vec(rho) (vec(A rho B) =
    (A (x) B^T) vec(rho)) such that the Lindblad generator at s is
    (1 - s) L_D + s L_P + Gamma D:

        L_X rho = -i [H_X, rho],   D rho = -(1/2) [S, [S, rho]].
    """
    dim = hamiltonian_driver.shape[0]
    _check_small(dim)
    ident = sp.identity(dim, format="csr", dtype=complex)

    def commutator(h):
        h = sp.csr_matrix(h, dtype=complex)
        return -1j * (sp.kron(h, ident) - sp.kron(ident, h.T))

    s = sp.csr_matrix(noise_op, dtype=complex)
    s2 = s @ s
    dissipator = -0.5 * (sp.kron(s2, ident) + sp.kron(ident, s2.T) - 2 * sp.kron(s, s.T))
    return (
        commutator(hamiltonian_driver).tocsr(),
        commutator(hamiltonian_target).tocsr(),
        dissipator.tocsr(),
    )


def lindblad_final_density(
    driver_hamiltonian,
    target_hamiltonian,
    noise_op,
    initial_state,
    schedule_ctrl,
    tf,
    gamma,
):
    """
    rho(T) of d rho/dt = -i [H_0, rho] - (Gamma/2) [S, [S, rho]] on the
    midpoint grid of src/time_grid.py: rho_{n+1} = exp(dt L(s_n)) rho_n,
    rho_0 = |psi0><psi0|. Returns the dense (2^N, 2^N) density matrix.
    """
    schedule_ctrl = np.asarray(schedule_ctrl, dtype=float).ravel()
    _, _, dt = make_time_grids(tf, len(schedule_ctrl))
    l_driver, l_target, dissipator = lindblad_superoperators(
        driver_hamiltonian, target_hamiltonian, noise_op
    )
    psi0 = np.asarray(initial_state, dtype=complex).ravel()
    dim = len(psi0)
    rho = np.outer(psi0, psi0.conj()).ravel()
    noise = gamma * dissipator
    for s_n in schedule_ctrl:
        rho = expm_multiply(dt * ((1 - s_n) * l_driver + s_n * l_target + noise), rho)
    return rho.reshape(dim, dim)


def scheme_mean_density(
    driver_hamiltonian,
    target_hamiltonian,
    noise_op,
    initial_state,
    schedule_ctrl,
    tf,
    gamma,
    n_quadrature=40,
):
    """
    EXACT average rho = E[|psi_xi(T)><psi_xi(T)|] of the discrete trajectory
    scheme (no sampling error). The eta_n are independent, so the average
    factorizes into one channel per step,

        Phi_n(rho) = E_eta[U_n(eta) rho U_n(eta)^dagger],
        U_n(eta) = exp(-i dt [H_0(s_n) + sqrt(Gamma/dt) eta S]),

    evaluated by Gauss-Hermite quadrature (weight exp(-eta^2/2)) with
    n_quadrature nodes. Dense, small N only.
    """
    schedule_ctrl = np.asarray(schedule_ctrl, dtype=float).ravel()
    _, _, dt = make_time_grids(tf, len(schedule_ctrl))
    h_driver = np.asarray(sp.csr_matrix(driver_hamiltonian).toarray(), dtype=complex)
    _check_small(h_driver.shape[0])
    h_target = np.asarray(sp.csr_matrix(target_hamiltonian).toarray(), dtype=complex)
    s_op = np.asarray(sp.csr_matrix(noise_op).toarray(), dtype=complex)
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_quadrature)
    weights = weights / np.sqrt(2 * np.pi)
    amplitude = np.sqrt(gamma / dt)

    psi0 = np.asarray(initial_state, dtype=complex).ravel()
    rho = np.outer(psi0, psi0.conj())
    for s_n in schedule_ctrl:
        h0 = (1 - s_n) * h_driver + s_n * h_target
        new = np.zeros_like(rho)
        for node, weight in zip(nodes, weights):
            u = la.expm(-1j * dt * (h0 + amplitude * node * s_op))
            new += weight * (u @ rho @ u.conj().T)
        rho = new
    return rho


def density_population(rho, reference_states) -> float:
    """sum_n <r_n|rho|r_n> over orthonormal reference states (n, 2^N)."""
    refs = np.atleast_2d(reference_states)
    return float(np.einsum("ni,ij,nj->", refs.conj(), rho, refs).real)


def density_pi_plus(rho) -> float:
    """Tr(P_+ rho) = (1 + Tr(Pi rho)) / 2, Pi flipping every qubit."""
    rho = np.asarray(rho)
    trace_pi = np.trace(rho[:, ::-1])  # sum_i rho[i, 2^N - 1 - i]
    return float((np.trace(rho) + trace_pi).real / 2)


def density_observables(rho, trajectories: WhiteNoiseTrajectories, references=REFERENCES):
    """{name: float} of OBSERVABLES for a density matrix, with the references
    of a WhiteNoiseTrajectories object."""
    out = {
        ref: density_population(rho, trajectories.reference_states(ref))
        for ref in references
    }
    out["pi_plus"] = density_pi_plus(rho)
    return out
