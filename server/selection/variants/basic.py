"""
Basic / legacy client selection strategies.

Grouped selectors:
  select_all            -- all registered clients
  select_odd_even       -- alternating round parity
  select_highest_loss   -- top-50% by accumulated loss
  select_fastest        -- top-50% by accumulated training time
  select_lowest_energy  -- top-50% by accumulated energy
"""

from __future__ import annotations

from typing import Callable


def select_all(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """Select all available clients."""
    return client_ids


def select_odd_even(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """Alternate between odd and even indexed clients each round."""
    s = sorted(client_ids)
    if round_id % 2 == 1:
        return [s[i] for i in range(1, len(s), 2)]
    return [s[i] for i in range(0, len(s), 2)]


def select_highest_loss(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """Select top-50 % of clients by highest loss (loss_contribution)."""
    profiles = metrics.get("client_profiles", {})

    def get_loss(cid: str) -> float:
        prof = profiles.get(cid, {})
        # Give unexplored clients a high loss to ensure they are selected
        if prof.get("rounds_participated", 0) == 0:
            return float('inf')
        return float(prof.get("loss_contribution", 0.0))

    srt = sorted(client_ids, key=get_loss, reverse=True)
    return srt[: max(1, len(client_ids) // 2)]


def select_fastest(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """Select top-50 % of clients by shortest average training time."""
    profiles = metrics.get("client_profiles", {})

    def get_time(cid: str) -> float:
        prof = profiles.get(cid, {})
        # Give unexplored clients a low time to ensure they are selected
        if prof.get("rounds_participated", 0) == 0:
            return 0.0
        return float(prof.get("avg_training_time", float('inf')))

    srt = sorted(client_ids, key=get_time)
    return srt[: max(1, len(client_ids) // 2)]


def select_lowest_energy(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """Select top-50 % of clients by lowest accumulated energy."""
    sums = metrics.get("client_sums", {})
    srt  = sorted(client_ids,
                  key=lambda c: sums.get(c, {}).get("energy", 0.0))
    return srt[: max(1, len(client_ids) // 2)]


# ---------------------------------------------------------------------------
# Registry slice
# ---------------------------------------------------------------------------

BASIC_SELECTORS: dict[str, Callable] = {
    "select_all":           select_all,
    "select_odd_even":      select_odd_even,
    "select_highest_loss":  select_highest_loss,
    "select_fastest":       select_fastest,
    "select_lowest_energy": select_lowest_energy,
}
