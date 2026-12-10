"""3D NEU flight geometry, symmetric scenario transforms, and energy/advantage metrics."""
import math
from typing import Dict, Tuple
import numpy as np

GRAVITY_MPS2 = 9.80665
EARTH_RADIUS_M = 6371000.0
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi


def lla_to_neu(
    lon_deg: float,
    lat_deg: float,
    alt_m: float,
    ref_lon_deg: float = 120.0,
    ref_lat_deg: float = 60.0,
    ref_alt_m: float = 0.0,
) -> np.ndarray:
    """Convert geodetic (lon, lat, alt) to local North-East-Up (m)."""
    lat0_rad = ref_lat_deg * DEG2RAD
    north = EARTH_RADIUS_M * (lat_deg - ref_lat_deg) * DEG2RAD
    east = EARTH_RADIUS_M * math.cos(lat0_rad) * (lon_deg - ref_lon_deg) * DEG2RAD
    up = alt_m - ref_alt_m
    return np.array([north, east, up], dtype=np.float64)


def neu_to_lla(
    north_m: float,
    east_m: float,
    up_m: float,
    ref_lon_deg: float = 120.0,
    ref_lat_deg: float = 60.0,
    ref_alt_m: float = 0.0,
) -> Tuple[float, float, float]:
    """Convert local North-East-Up (m) back to geodetic (lon, lat, alt)."""
    lat0_rad = ref_lat_deg * DEG2RAD
    lat_deg = ref_lat_deg + (north_m / EARTH_RADIUS_M) * RAD2DEG
    cos_lat = max(1e-6, math.cos(lat0_rad))
    lon_deg = ref_lon_deg + (east_m / (EARTH_RADIUS_M * cos_lat)) * RAD2DEG
    alt_m = ref_alt_m + up_m
    return float(lon_deg), float(lat_deg), float(alt_m)


def rotate_neu_and_heading(
    north_m: float,
    east_m: float,
    heading_deg: float,
    delta_psi_deg: float,
) -> Tuple[float, float, float]:
    """Clockwise azimuth rotation around local Up axis (0 deg = North, 90 deg = East)."""
    theta = delta_psi_deg * DEG2RAD
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rot_n = north_m * cos_t - east_m * sin_t
    rot_e = north_m * sin_t + east_m * cos_t
    rot_psi = (heading_deg + delta_psi_deg) % 360.0
    return float(rot_n), float(rot_e), float(rot_psi)


def specific_energy_m(altitude_m: float, speed_mps: float) -> float:
    """Specific energy height E_s = h + v^2 / (2g) in meters."""
    return float(altitude_m) + (float(speed_mps) ** 2) / (2.0 * GRAVITY_MPS2)


def compute_relative_geometry(
    ego_pos_neu: np.ndarray,
    ego_vel_neu: np.ndarray,
    opp_pos_neu: np.ndarray,
    opp_vel_neu: np.ndarray,
    cone_ao_deg: float = 30.0,
    cone_ta_deg: float = 60.0,
    cone_min_dist_m: float = 150.0,
    cone_max_dist_m: float = 1000.0,
    range_scale_m: float = 3000.0,
    range_knee_m: float = 1000.0,
) -> Dict[str, float]:
    """
    Compute 3D relative pursuit geometry in NEU coordinates:
      - distance_m: 3D slant range ||p_opp - p_ego||
      - ao_deg: Angle Off (ego velocity vector vs LOS from ego to opp), [0, 180]
      - ta_deg: Target Aspect (opp velocity vector vs LOS from ego to opp; 0 = dead six), [0, 180]
      - in_tail_cone: 1.0 if inside tail-tracking cone, else 0.0
      - s_geom: strictly antisymmetric instantaneous geometric advantage in [-1, 1]
      - delta_es_m: specific energy difference E_s(ego) - E_s(opp) in meters
    """
    rel_pos = np.asarray(opp_pos_neu, dtype=np.float64) - np.asarray(ego_pos_neu, dtype=np.float64)
    dist_m = float(np.linalg.norm(rel_pos))

    v_ego = np.asarray(ego_vel_neu, dtype=np.float64)
    v_opp = np.asarray(opp_vel_neu, dtype=np.float64)
    speed_ego = float(np.linalg.norm(v_ego))
    speed_opp = float(np.linalg.norm(v_opp))

    if dist_m < 1e-6:
        ao_deg = 90.0
        ta_deg = 90.0
        s_geom = 0.0
    else:
        u_los = rel_pos / dist_m
        if speed_ego < 1e-6:
            ao_deg = 90.0
        else:
            cos_ao = float(np.clip(np.dot(v_ego / speed_ego, u_los), -1.0, 1.0))
            ao_deg = math.acos(cos_ao) * RAD2DEG

        if speed_opp < 1e-6:
            ta_deg = 90.0
        else:
            cos_ta = float(np.clip(np.dot(v_opp / speed_opp, u_los), -1.0, 1.0))
            ta_deg = math.acos(cos_ta) * RAD2DEG

        g_dist = math.exp(-max(0.0, dist_m - range_knee_m) / max(1.0, range_scale_m))
        s_geom = g_dist * (1.0 - (ao_deg + ta_deg) / 180.0)

    in_cone = (
        (ao_deg < cone_ao_deg)
        and (ta_deg < cone_ta_deg)
        and (cone_min_dist_m <= dist_m <= cone_max_dist_m)
    )

    es_ego = specific_energy_m(float(ego_pos_neu[2]), speed_ego)
    es_opp = specific_energy_m(float(opp_pos_neu[2]), speed_opp)

    return {
        "distance_m": dist_m,
        "ao_deg": ao_deg,
        "ta_deg": ta_deg,
        "in_tail_cone": 1.0 if in_cone else 0.0,
        "s_geom": float(s_geom),
        "es_ego_m": es_ego,
        "es_opp_m": es_opp,
        "delta_es_m": es_ego - es_opp,
        "ego_speed_mps": speed_ego,
        "opp_speed_mps": speed_opp,
    }