"""GPU products: same answers as the CPU, skipped without a CUDA GPU."""

from __future__ import annotations

import numpy as np
import pytest

from chladni_topopt.eigen import ShiftInvertEigen
from chladni_topopt.gpu import gpu_available
from chladni_topopt.linalg import SuperLUFactorizer
from chladni_topopt.material import SIMPTwoMaterial

pytestmark = pytest.mark.skipif(not gpu_available(), reason="no CUDA GPU")


@pytest.fixture(scope="module")
def km(mesh, assembler):
    material = SIMPTwoMaterial(e1=68.5e9, e2=1.0e9, rho1=2700.0, rho2=1180.0)
    x = np.random.default_rng(0).uniform(0.3, 0.7, mesh.n_elem)
    return assembler.stiffness(material.youngs(x)), assembler.mass(material.density(x))


def test_gpu_product_matches_cpu(km):
    from chladni_topopt.gpu import GPUProductOperator

    _, m = km
    op = GPUProductOperator(m)
    rng = np.random.default_rng(1)
    v, V = rng.standard_normal(m.shape[0]), rng.standard_normal((m.shape[0], 3))
    assert np.allclose(op.matvec(v), m @ v, rtol=1e-12, atol=0)
    assert np.allclose(op.matmat(V), m @ V, rtol=1e-12, atol=0)
    op.update(2.0 * m)
    assert np.allclose(op.matvec(v), 2.0 * (m @ v), rtol=1e-12, atol=0)


def test_eigensolver_with_gpu_products_matches_cpu(km, dofs):
    k, m = km
    cpu = ShiftInvertEigen(n_modes=6, factorizer=SuperLUFactorizer()).solve(k, m, dofs)
    gpu = ShiftInvertEigen(n_modes=6, factorizer=SuperLUFactorizer(), gpu_products=True).solve(k, m, dofs)
    assert np.max(np.abs(gpu.values - cpu.values) / cpu.values) < 1e-10
    mac = np.abs(np.einsum("ik,ik->k", gpu.reduced, m @ cpu.reduced))
    assert mac.min() > 1 - 1e-8
