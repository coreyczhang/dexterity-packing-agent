#!/usr/bin/env python3
"""
Dexterity Foresight API Challenge — Truck Packing Agent

Algorithm: Extreme-Point 3D Bin Packing (O(n) candidates, numpy-vectorised).

For each new box we:
  1. Generate O(n) candidate (x, y) positions from all placed-box XY corners
     plus the origin.  For each candidate we try 4 XY-corner placements
     of the new box.
  2. For all 6 axis-aligned orientations, compute floor-Z and collision
     checks in one vectorised numpy pass over all M placed boxes.
  3. Score by (x_back, z_floor, y0, x0) — pack forward-low-left-close.
  4. Require adequate bottom support (≥ 30% area) to prevent topple in
     compete mode.
  5. After each API response, rebuild box list from post-physics positions.

Usage:
    python packing_agent.py <api_key> [--mode dev|compete] [--games N]
"""

import requests
import numpy as np
import sys
import time

BASE_URL = "https://dexterity.ai/challenge/api"

TRUCK_X = 2.0     # depth  (X — loading direction)
TRUCK_Y = 2.6     # width  (Y — left → right)
TRUCK_Z = 2.75    # height (Z — floor → ceiling)

EPS = 1e-5        # tolerance for overlap / bounds checks
SUPPORT_FRAC = 0.3  # minimum fraction of bottom face that must be supported

# ─────────────────────────────────────────────────────────────────────────────
# 6 axis-aligned orientations  (quaternion [w,x,y,z],  dimension permutation)
# perm = (i,j,k) → truck-X uses dims[i], truck-Y uses dims[j], truck-Z uses dims[k]
# ─────────────────────────────────────────────────────────────────────────────
ORIENTATIONS = [
    ([1.0,        0.0,       0.0,       0.0      ], (0, 1, 2)),
    ([0.7071068,  0.7071068, 0.0,       0.0      ], (0, 2, 1)),
    ([0.7071068,  0.0,       0.0,       0.7071068], (1, 0, 2)),
    ([0.7071068,  0.0,       0.7071068, 0.0      ], (2, 1, 0)),
    ([0.5,        0.5,       0.5,       0.5      ], (2, 0, 1)),
    ([0.5,       -0.5,      -0.5,      -0.5      ], (1, 2, 0)),
]


def _quat_to_aabb_half(dims, quat):
    w, x, y, z = quat
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)  ],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)  ],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)],
    ])
    return np.abs(R) @ (np.array(dims, dtype=float) / 2.0)


# ─────────────────────────────────────────────────────────────────────────────
# TruckPacker
# ─────────────────────────────────────────────────────────────────────────────
class TruckPacker:
    def __init__(self):
        # Box AABBs as 6 parallel float64 arrays
        self._bx0 = np.empty(0)
        self._bx1 = np.empty(0)
        self._by0 = np.empty(0)
        self._by1 = np.empty(0)
        self._bz0 = np.empty(0)
        self._bz1 = np.empty(0)

    # ── state management ────────────────────────────────────────────────────
    def _add_box_aabb(self, x0, y0, z0, x1, y1, z1):
        self._bx0 = np.append(self._bx0, x0)
        self._bx1 = np.append(self._bx1, x1)
        self._by0 = np.append(self._by0, y0)
        self._by1 = np.append(self._by1, y1)
        self._bz0 = np.append(self._bz0, z0)
        self._bz1 = np.append(self._bz1, z1)

    def record_local_placement(self, p):
        hx, hy, hz = p['_hx'], p['_hy'], p['_hz']
        cx, cy, cz = p['cx'], p['cy'], p['cz']
        self._add_box_aabb(cx-hx, cy-hy, cz-hz, cx+hx, cy+hy, cz+hz)

    def rebuild_from_api(self, placed_boxes):
        self._bx0 = np.empty(0)
        self._bx1 = np.empty(0)
        self._by0 = np.empty(0)
        self._by1 = np.empty(0)
        self._bz0 = np.empty(0)
        self._bz1 = np.empty(0)
        for b in placed_boxes:
            pos  = b['position']
            half = _quat_to_aabb_half(b['dimensions'], b['orientation_wxyz'])
            self._add_box_aabb(
                pos[0]-half[0], pos[1]-half[1], pos[2]-half[2],
                pos[0]+half[0], pos[1]+half[1], pos[2]+half[2],
            )

    # ── placement finder ────────────────────────────────────────────────────
    def find_best_placement(self, dims):
        """
        Find best placement for dims=[d0,d1,d2].
        Score: (x_back, z_floor, y0, x0) — pack forward-low-left-close.
        Returns dict or None.
        """
        M = len(self._bx0)

        # Candidate (x,y) positions: corners of all placed boxes + origin
        if M == 0:
            cand_x = np.array([0.0])
            cand_y = np.array([0.0])
        else:
            cx_arr = np.concatenate([[0.0], self._bx0, self._bx1])
            cy_arr = np.concatenate([[0.0], self._by0, self._by1])
            cand_x = np.unique(cx_arr)
            cand_y = np.unique(cy_arr)

        best_score = (TRUCK_X + 1.0, TRUCK_Z + 1.0, TRUCK_Y + 1.0, TRUCK_X + 1.0)
        best = None

        for quat, perm in ORIENTATIONS:
            dx = float(dims[perm[0]])
            dy = float(dims[perm[1]])
            dz = float(dims[perm[2]])

            # Build all (x0, y0) candidate pairs via meshgrid, then 4 corner offsets
            cx_g, cy_g = np.meshgrid(cand_x, cand_y, indexing='ij')
            base_x = cx_g.ravel()   # (N,)
            base_y = cy_g.ravel()

            # Try: box with each of its 4 XY corners placed at each candidate
            x0_offsets = [0.0, -dx, 0.0, -dx]
            y0_offsets = [0.0, 0.0, -dy, -dy]

            for ox, oy in zip(x0_offsets, y0_offsets):
                x0_all = base_x + ox
                y0_all = base_y + oy

                # Truck XY bounds
                keep = (
                    (x0_all >= -EPS) & (x0_all + dx <= TRUCK_X + EPS) &
                    (y0_all >= -EPS) & (y0_all + dy <= TRUCK_Y + EPS)
                )
                x0_all = x0_all[keep]
                y0_all = y0_all[keep]
                N = len(x0_all)
                if N == 0:
                    continue

                if M == 0:
                    z0_all = np.zeros(N)
                    support_ok = np.ones(N, dtype=bool)
                    no_ov = np.ones(N, dtype=bool)
                else:
                    # XY overlap (N × M)
                    xo = (
                        (x0_all[:, None] < self._bx1[None, :] - EPS) &
                        (x0_all[:, None] + dx > self._bx0[None, :] + EPS) &
                        (y0_all[:, None] < self._by1[None, :] - EPS) &
                        (y0_all[:, None] + dy > self._by0[None, :] + EPS)
                    )  # (N, M)

                    # Floor Z: max bz1 of XY-overlapping boxes
                    z0_all = np.where(xo, self._bz1[None, :], 0.0).max(axis=1)

                    # ── Support check ──────────────────────────────────────
                    # A box at z0 > 0 must have ≥ SUPPORT_FRAC of its bottom
                    # face area on top of existing boxes at z = z0.
                    on_floor = z0_all < EPS
                    support_ok = on_floor.copy()

                    not_floor = ~on_floor
                    if not_floor.any():
                        nf_idx = np.where(not_floor)[0]
                        z0_nf = z0_all[nf_idx]          # (K,)
                        x0_nf = x0_all[nf_idx]
                        y0_nf = y0_all[nf_idx]

                        # Find boxes whose top face is at z0 for each candidate
                        at_floor = np.abs(self._bz1[None, :] - z0_nf[:, None]) < EPS * 100  # (K, M)

                        # XY overlap for support computation (gentler EPS)
                        sx_ov = (
                            (x0_nf[:, None] < self._bx1[None, :] + EPS) &
                            (x0_nf[:, None] + dx > self._bx0[None, :] - EPS) &
                            (y0_nf[:, None] < self._by1[None, :] + EPS) &
                            (y0_nf[:, None] + dy > self._by0[None, :] - EPS)
                        )

                        # Overlap area per box: min of right edges - max of left edges
                        ox_len = np.minimum(x0_nf[:, None] + dx, self._bx1[None, :]) - \
                                 np.maximum(x0_nf[:, None],       self._bx0[None, :])
                        oy_len = np.minimum(y0_nf[:, None] + dy, self._by1[None, :]) - \
                                 np.maximum(y0_nf[:, None],       self._by0[None, :])
                        ox_len = np.maximum(ox_len, 0.0)
                        oy_len = np.maximum(oy_len, 0.0)

                        support_area = (ox_len * oy_len * at_floor * sx_ov).sum(axis=1)
                        support_ok[nf_idx] = support_area >= (dx * dy * SUPPORT_FRAC - EPS)

                    # Height check
                    vert_ok = z0_all + dz <= TRUCK_Z + EPS

                    # Full 3D overlap (including Z)
                    zo = (
                        (z0_all[:, None] < self._bz1[None, :] - EPS) &
                        (z0_all[:, None] + dz > self._bz0[None, :] + EPS)
                    )
                    full_ov = xo & zo
                    no_ov = ~full_ov.any(axis=1) & vert_ok

                valid = no_ov & support_ok
                if not valid.any():
                    continue

                x0v = x0_all[valid]
                y0v = y0_all[valid]
                z0v = z0_all[valid]
                x_back = x0v + dx

                # (x_back, z_floor, y0, x0) — lexicographic minimum
                idx = int(np.lexsort((x0v, y0v, z0v, x_back))[0])
                score = (float(x_back[idx]), float(z0v[idx]),
                         float(y0v[idx]),  float(x0v[idx]))

                if score < best_score:
                    best_score = score
                    best = {
                        'cx':   float(x0v[idx]) + dx / 2,
                        'cy':   float(y0v[idx]) + dy / 2,
                        'cz':   float(z0v[idx]) + dz / 2,
                        'quat': quat,
                        '_hx':  dx / 2,
                        '_hy':  dy / 2,
                        '_hz':  dz / 2,
                    }

        return best


# ─────────────────────────────────────────────────────────────────────────────
# Game runner
# ─────────────────────────────────────────────────────────────────────────────
def run_game(api_key: str, mode: str = "dev", verbose: bool = True) -> float:
    packer = TruckPacker()

    try:
        resp = requests.post(f"{BASE_URL}/start",
                             json={"api_key": api_key, "mode": mode},
                             timeout=30).json()
    except Exception as e:
        print(f"Error starting game: {e}")
        return 0.0

    if "error" in resp:
        print(f"API error: {resp['error']} — {resp.get('message','')}")
        return 0.0

    game_id     = resp["game_id"]
    box         = resp["current_box"]
    total_boxes = resp["boxes_remaining"] + 1

    if verbose:
        print(f"[{mode.upper()}] Game {game_id} | {total_boxes} boxes")

    placed_count  = 0
    final_density = 0.0

    while box:
        dims   = box["dimensions"]
        box_id = box["id"]

        placement = packer.find_best_placement(dims)
        if placement is None:
            if verbose:
                print(f"  No valid placement after {placed_count} boxes — stopping.")
            try:
                requests.post(f"{BASE_URL}/stop",
                              json={"game_id": game_id, "api_key": api_key},
                              timeout=10)
            except Exception:
                pass
            break

        try:
            resp = requests.post(f"{BASE_URL}/place", json={
                "game_id":          game_id,
                "box_id":           box_id,
                "position":         [placement['cx'], placement['cy'], placement['cz']],
                "orientation_wxyz": placement['quat'],
            }, timeout=30).json()
        except Exception as e:
            print(f"  Request error: {e}")
            break

        if resp.get("status") == "error" or "error" in resp:
            print(f"  Placement error: {resp.get('error')} — {resp.get('message','')}")
            break

        placed_count  += 1
        final_density  = resp.get("density", 0.0)
        game_status    = resp.get("game_status", "in_progress")
        placed_boxes   = resp.get("placed_boxes", [])

        if placed_boxes:
            packer.rebuild_from_api(placed_boxes)
        else:
            packer.record_local_placement(placement)

        if verbose and placed_count % 20 == 0:
            print(f"  Placed {placed_count}/{total_boxes}  density={final_density:.4f}")

        if game_status == "completed":
            reason = resp.get("termination_reason", "done")
            if verbose:
                print(f"  Game done ({reason})  density={final_density:.4f}")
            return final_density

        box = resp.get("current_box")

    if verbose:
        print(f"  Final density={final_density:.4f} ({placed_count} boxes placed)")
    return final_density


# ─────────────────────────────────────────────────────────────────────────────
# Multi-game runner
# ─────────────────────────────────────────────────────────────────────────────
def run_many_games(api_key: str, mode: str = "compete",
                   num_games: int = 10, delay_secs: float = 1.0):
    densities = []
    for i in range(num_games):
        print(f"\n=== Game {i+1}/{num_games} ===")
        d = run_game(api_key, mode=mode, verbose=True)
        densities.append(d)
        if i < num_games - 1 and delay_secs > 0:
            time.sleep(delay_secs)

    arr = np.array(densities)
    print(f"\n{'='*40}")
    print(f"Games:  {len(arr)}")
    print(f"Mean:   {arr.mean():.4f}")
    print(f"Best:   {arr.max():.4f}")
    print(f"Worst:  {arr.min():.4f}")
    if len(arr) >= 4:
        q1, q3  = np.percentile(arr, [25, 75])
        iqm     = arr[(arr >= q1) & (arr <= q3)]
        print(f"IQM:    {iqm.mean():.4f}  (leaderboard score)")
    return list(densities)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Dexterity Foresight Packing Agent")
    parser.add_argument("api_key")
    parser.add_argument("--mode",  default="dev", choices=["dev", "compete"])
    parser.add_argument("--games", type=int,   default=1)
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()

    if args.games == 1:
        run_game(args.api_key, mode=args.mode, verbose=True)
    else:
        run_many_games(args.api_key, mode=args.mode,
                       num_games=args.games, delay_secs=args.delay)


if __name__ == "__main__":
    main()
