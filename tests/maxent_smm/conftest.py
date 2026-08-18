"""Backend parameterisation for the differential tests."""

from __future__ import annotations

import pytest

from _harness import BACKENDS


@pytest.fixture(params=sorted(BACKENDS))
def backend(request):
    """Parameterised over both solvers; the test body is backend-agnostic."""
    return BACKENDS[request.param], request.param
