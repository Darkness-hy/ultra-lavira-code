"""Declarative affordance-mapped contact and gripping force profiles for Marvin Pro.

Maps platform-agnostic physical affordance flags (`is_fragile`, `is_hollow_container`,
`compliance`) to bounded gripper squeeze/torque targets and 7-DoF arm force limits,
with zero object-name or hard-coded task branches.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ContactMode(str, Enum):
    """Canonical physical contact regimes."""

    RIGID = "RIGID"
    COMPLIANT = "COMPLIANT"
    FRAGILE = "FRAGILE"
    INSERTION = "INSERTION"


@dataclass(frozen=True)
class ForceProfile:
    """Unified gripper and arm-contact force limits for a manipulation phase."""

    mode: ContactMode
    name: str
    squeeze_m: float           # Post-contact jaw squeeze travel (m)
    tau_contact_nm: float      # Gripper contact-detection torque threshold (Nm)
    tau_hold_min_nm: float     # Closed-loop clamping minimum hold torque (Nm)
    fz_limit_n: float          # Downward TCP Fz hard guard limit (N)
    fxy_limit_n: float         # Lateral TCP Fxy hard guard limit (N)
    w_tau_limit_nm: float      # Wrist joints (J4-J7) external delta-torque guard (Nm)
    s_tau_limit_nm: float      # Shoulder joints (J1-J3) external delta-torque guard (Nm)
    touchdown_fz_n: float = 5.0      # Soft touchdown vertical force trigger (N)
    touchdown_wrist_nm: float = 1.8  # Soft touchdown wrist torque trigger (Nm)


PROFILE_RIGID = ForceProfile(
    mode=ContactMode.RIGID,
    name="RIGID",
    squeeze_m=0.011,
    tau_contact_nm=0.55,
    tau_hold_min_nm=0.42,
    fz_limit_n=30.0,
    fxy_limit_n=48.0,
    w_tau_limit_nm=6.2,
    s_tau_limit_nm=18.0,
    touchdown_fz_n=4.8,
    touchdown_wrist_nm=1.8,
)

PROFILE_COMPLIANT = ForceProfile(
    mode=ContactMode.COMPLIANT,
    name="COMPLIANT",
    squeeze_m=0.0085,
    tau_contact_nm=0.56,
    tau_hold_min_nm=0.48,
    fz_limit_n=28.0,
    fxy_limit_n=42.0,
    w_tau_limit_nm=5.5,
    s_tau_limit_nm=16.0,
    touchdown_fz_n=4.2,
    touchdown_wrist_nm=1.6,
)

PROFILE_FRAGILE = ForceProfile(
    mode=ContactMode.FRAGILE,
    name="FRAGILE",
    squeeze_m=0.005,
    tau_contact_nm=0.32,
    tau_hold_min_nm=0.22,
    fz_limit_n=18.0,
    fxy_limit_n=28.0,
    w_tau_limit_nm=4.2,
    s_tau_limit_nm=14.0,
    touchdown_fz_n=3.2,
    touchdown_wrist_nm=1.3,
)

PROFILE_INSERTION = ForceProfile(
    mode=ContactMode.INSERTION,
    name="INSERTION",
    squeeze_m=0.014,
    tau_contact_nm=0.50,
    tau_hold_min_nm=0.68,
    fz_limit_n=36.0,
    fxy_limit_n=48.0,
    w_tau_limit_nm=7.5,
    s_tau_limit_nm=20.0,
    touchdown_fz_n=6.0,
    touchdown_wrist_nm=2.0,
)

FORCE_PROFILES: dict[str, ForceProfile] = {
    ContactMode.RIGID.value: PROFILE_RIGID,
    ContactMode.COMPLIANT.value: PROFILE_COMPLIANT,
    ContactMode.FRAGILE.value: PROFILE_FRAGILE,
    ContactMode.INSERTION.value: PROFILE_INSERTION,
}


def select_force_profile(
    affordance: Any = None,
    *,
    mode: ContactMode | str | None = None,
    is_insertion: bool = False,
    soft_touchdown: bool = False,
) -> ForceProfile:
    """Select a `ForceProfile` from an explicit `ContactMode` or physical `Affordance` flags."""
    if mode is not None:
        key = mode.value if isinstance(mode, ContactMode) else str(mode).strip().upper()
        if key in FORCE_PROFILES:
            return FORCE_PROFILES[key]
    if is_insertion:
        return PROFILE_INSERTION
    if affordance is None:
        return PROFILE_INSERTION if soft_touchdown else PROFILE_RIGID

    if isinstance(affordance, dict):
        is_fragile = bool(affordance.get("is_fragile", False))
        is_hollow = bool(
            affordance.get("is_hollow_container", False)
            or affordance.get("hollow", False)
            or affordance.get("open_container", False)
        )
        compliance = str(affordance.get("compliance", "") or "").strip().lower()
    else:
        is_fragile = bool(getattr(affordance, "is_fragile", False))
        is_hollow = bool(getattr(affordance, "is_hollow_container", False))
        compliance = str(getattr(affordance, "compliance", "") or "").strip().lower()

    if is_fragile or compliance == "fragile":
        return PROFILE_FRAGILE
    if is_hollow or compliance in ("compliant", "soft", "deformable"):
        return PROFILE_COMPLIANT
    if soft_touchdown:
        return PROFILE_INSERTION
    return PROFILE_RIGID


# Convenient concise aliases
ContactProfile = ForceProfile
RIGID = PROFILE_RIGID
COMPLIANT = PROFILE_COMPLIANT
FRAGILE = PROFILE_FRAGILE
INSERTION = PROFILE_INSERTION
CONTACT_PROFILES = FORCE_PROFILES
profile_from_affordance = select_force_profile

__all__ = [
    "COMPLIANT",
    "CONTACT_PROFILES",
    "ContactMode",
    "ContactProfile",
    "FORCE_PROFILES",
    "FRAGILE",
    "ForceProfile",
    "INSERTION",
    "PROFILE_COMPLIANT",
    "PROFILE_FRAGILE",
    "PROFILE_INSERTION",
    "PROFILE_RIGID",
    "RIGID",
    "profile_from_affordance",
    "select_force_profile",
]
