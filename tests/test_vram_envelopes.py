"""Tests for dynamic workstation envelope VRAM safety margins in VramAdmission."""
from __future__ import annotations

import pytest

from thoth_gateway.dataplane.vram import VramAdmission


def test_workstation_envelope_margins() -> None:
    vram = VramAdmission()
    assert vram.effective_margin_mib("amd") >= 2560
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("idle")
    assert vram.effective_margin_mib("amd") == 1024
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("heavy")
    assert vram.effective_margin_mib("amd") == 16384
    assert vram.effective_margin_mib("nvidia") == 0

    with pytest.raises(ValueError):
        vram.set_workstation_envelope("unknown")
