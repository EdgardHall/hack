"""
_unitree_publisher.py — Pont entre MuJoCo téléop et vrai robot Unitree H1/G1.

Protocole (DDS via unitree_sdk2py) :
  Main Inspire  → topic "rt/inspire/cmd"   (MotorCmds_, 12 moteurs, valeurs [0,1])
  Bras H1-2     → topic "rt/arm_sdk"       (LowCmd_, PD control, rad)

Utilisation :
    import _unitree_publisher as up
    up.init("eth0")          # interface réseau vers le robot
    up.publish(data)         # data = MjData MuJoCo (appelé chaque frame)
    up.close()
"""

import threading
import numpy as np
from typing import Optional

# ── Limites MuJoCo Inspire Hand (pour normalisation → [0,1]) ─────────────────
# Joint order dans data.ctrl (ik_retargeting.py) :
#  [0]  thumb_yaw        (0 → 1.308 rad)   ← thumb_rotation dans DDS
#  [1]  thumb_cmc_pitch  (0 → 0.6 rad)
#  [2]  thumb_mcp        (0 → 0.8 rad)
#  [3]  thumb_ip         (0 → 0.4 rad)
#  [4]  index_mcp        (0 → 1.47 rad)
#  [5]  index_pip        (0 → 1.56 rad)
#  [6]  middle_mcp       (0 → 1.47 rad)
#  [7]  middle_pip       (0 → 1.56 rad)
#  [8]  ring_mcp         (0 → 1.47 rad)
#  [9]  ring_pip         (0 → 1.56 rad)
# [10]  pinky_mcp        (0 → 1.47 rad)
# [11]  pinky_pip        (0 → 1.56 rad)

_MUJOCO_MAX = np.array([
    1.308, 0.6, 0.8, 0.4,   # thumb yaw, cmc, mcp, ip
    1.47,  1.56,             # index  mcp, pip
    1.47,  1.56,             # middle mcp, pip
    1.47,  1.56,             # ring   mcp, pip
    1.47,  1.56,             # pinky  mcp, pip
], dtype=float)

# ── Mapping MuJoCo [0:12] → DDS Inspire [0:6] ────────────────────────────────
# DDS order per hand: [pinky, ring, middle, index, thumb_bend, thumb_rotation]
# Each DDS value is the AVERAGE of proximal+intermediate joints, normalised [0,1]
# 0 = fully closed, 1 = fully open
def _mujoco_to_inspire(ctrl12: np.ndarray) -> np.ndarray:
    """
    Map 12 MuJoCo joint angles (radians) → 6 normalised Inspire Hand values [0,1].
    Normalisation: 0 = open (0 rad), 1 = closed (joint_max rad).
    """
    n = np.clip(ctrl12, 0.0, _MUJOCO_MAX) / _MUJOCO_MAX  # → [0,1] bend ratio

    pinky  = (n[10] + n[11]) * 0.5
    ring   = (n[8]  + n[9])  * 0.5
    middle = (n[6]  + n[7])  * 0.5
    index  = (n[4]  + n[5])  * 0.5
    thumb_bend = (n[1] + n[2] + n[3]) / 3.0
    thumb_rot  = n[0]

    return np.array([pinky, ring, middle, index, thumb_bend, thumb_rot], dtype=float)

# ── H1-2 bras : indices joints dans LowCmd_ ───────────────────────────────────
# Source exacte: unitree_sdk2/example/h1/high_level/h1_2_arm_sdk_dds_example.cpp
#
# Le message LowCmd_ contient 35 slots (indices 0-34).
# rt/arm_sdk est un OVERLAY sur le locomotion controller :
#   - Jambes  (0-11)  : ignorées — contrôlées par rt/lowcmd (locomotion)
#   - Waist   (12)    : kWaistYaw   — on envoie 0 (torse fixe)
#   - Gauche  (13-19) : kLeftShoulderPitch … kLeftWristYaw
#   - Droite  (20-26) : kRightShoulderPitch … kRightWristYaw
#   - Weight  (27)    : kNotUsedJoint — 0=passif (loco prend le relais), 1=actif
#   - 28-34           : ignorés
#
# Ordre des 7 joints bras (même pour gauche et droite) :
#   [0] shoulder_pitch, [1] shoulder_roll, [2] shoulder_yaw,
#   [3] elbow, [4] wrist_roll, [5] wrist_pitch, [6] wrist_yaw
_H1_WAIST_IDX     = 12   # kWaistYaw — envoyé à 0 (torse non contrôlé)
_H1_LEFT_ARM_IDX  = [13, 14, 15, 16, 17, 18, 19]  # ← GAUCHE
_H1_RIGHT_ARM_IDX = [20, 21, 22, 23, 24, 25, 26]  # ← DROITE
_WEIGHT_IDX       = 27   # kNotUsedJoint — poids de contrôle (0=passif, 1=actif)

# PD gains officiels (source: h1_2 example kp_array / kd_array)
_KP = np.array([120., 120., 80., 50., 50., 50., 50.], dtype=float)
_KD = np.array([  2.,   2.,  1.5,  1.,  1.,  1.,  1.], dtype=float)
# Waist PD (même exemple, dernier élément : kp=200, kd=2)
_WAIST_KP = 200.
_WAIST_KD = 2.

# Vitesse max par frame (rad) pour limiter les à-coups
_MAX_DELTA = 0.01   # 0.01 rad/frame @ 50Hz = 0.5 rad/s


# ── State ─────────────────────────────────────────────────────────────────────
_initialized   = False
_hand_pub      = None    # ChannelPublisher pour rt/inspire/cmd
_arm_pub       = None    # ChannelPublisher pour rt/arm_sdk
_hand_cmd      = None    # MotorCmds_ instance
_arm_cmd       = None    # LowCmd_ instance
_weight        = 0.0     # poids de contrôle bras (rampe de 0→1)
_last_arm_q_r  = np.zeros(7)
_last_arm_q_l  = np.zeros(7)
_lock          = threading.Lock()


def init(network_interface: str = "eth0") -> bool:
    """
    Initialise le DDS et crée les publishers.
    Appeler UNE FOIS avant la boucle.
    """
    global _initialized, _hand_pub, _arm_pub, _hand_cmd, _arm_cmd

    try:
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactory
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

        ChannelFactory.Instance().Init(0, network_interface)

        # Main Inspire
        _hand_cmd = MotorCmds_()
        _hand_cmd.cmds = [type(_hand_cmd.cmds[0])() for _ in range(12)]
        _hand_pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
        _hand_pub.Init()

        # Bras H1-2
        _arm_cmd = LowCmd_()
        _arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        _arm_pub.Init()

        _initialized = True
        print(f"[UnitreePub] ✓ DDS initialisé sur {network_interface}")
        print(f"[UnitreePub]   Main → rt/inspire/cmd")
        print(f"[UnitreePub]   Bras → rt/arm_sdk")
        return True

    except ImportError:
        print("[UnitreePub] ⚠  unitree_sdk2py non installé — publication désactivée")
        print("[UnitreePub]   Installe avec : pip install unitree_sdk2py")
        return False
    except Exception as e:
        print(f"[UnitreePub] ⚠  Erreur init DDS : {e}")
        return False


def publish(ctrl: np.ndarray,
            arm_q_right: Optional[np.ndarray] = None,
            arm_q_left:  Optional[np.ndarray] = None) -> None:
    """
    Publie une frame vers le robot réel.

    Args:
        ctrl        : np.ndarray shape (24,) — data.ctrl[0:24] de MuJoCo
                      [0:12] = main droite, [12:24] = main gauche
        arm_q_right : np.ndarray shape (7,) — angles bras droit (rad), optionnel
        arm_q_left  : np.ndarray shape (7,) — angles bras gauche (rad), optionnel
    """
    if not _initialized:
        return

    global _weight, _last_arm_q_r, _last_arm_q_l

    with _lock:
        # ── Main droite + gauche ──────────────────────────────────────────────
        dds_right = _mujoco_to_inspire(ctrl[:12])
        dds_left  = _mujoco_to_inspire(ctrl[12:24])

        for i in range(6):
            _hand_cmd.cmds[i].q     = float(dds_right[i])
            _hand_cmd.cmds[i + 6].q = float(dds_left[i])
        _hand_pub.Write(_hand_cmd)

        # ── Bras (optionnel) ──────────────────────────────────────────────────
        if arm_q_right is not None or arm_q_left is not None:
            _weight = min(1.0, _weight + 0.004)  # rampe 0→1 en ~250 frames

            # Velocity limiting
            if arm_q_right is not None:
                delta_r = np.clip(arm_q_right - _last_arm_q_r, -_MAX_DELTA, _MAX_DELTA)
                _last_arm_q_r = _last_arm_q_r + delta_r

            if arm_q_left is not None:
                delta_l = np.clip(arm_q_left - _last_arm_q_l, -_MAX_DELTA, _MAX_DELTA)
                _last_arm_q_l = _last_arm_q_l + delta_l

            for i, idx in enumerate(_H1_RIGHT_ARM_IDX):
                m = _arm_cmd.motor_cmd[idx]
                m.q     = float(_last_arm_q_r[i])
                m.dq    = 0.0
                m.tau   = 0.0
                m.kp    = float(_KP[i])
                m.kd    = float(_KD[i])

            for i, idx in enumerate(_H1_LEFT_ARM_IDX):
                m = _arm_cmd.motor_cmd[idx]
                m.q     = float(_last_arm_q_l[i])
                m.dq    = 0.0
                m.tau   = 0.0
                m.kp    = float(_KP[i])
                m.kd    = float(_KD[i])

            # Waist : envoyé à 0 (torse fixe) — requis par le firmware
            w = _arm_cmd.motor_cmd[_H1_WAIST_IDX]
            w.q  = 0.0
            w.dq = 0.0
            w.tau = 0.0
            w.kp = _WAIST_KP
            w.kd = _WAIST_KD

            _arm_cmd.motor_cmd[_WEIGHT_IDX].q = float(_weight)
            _arm_pub.Write(_arm_cmd)


def close() -> None:
    """Rampe de désactivation — appeler à l'arrêt."""
    global _weight
    if not _initialized:
        return
    _weight = 0.0
    if _arm_cmd is not None and _arm_pub is not None:
        _arm_cmd.motor_cmd[_WEIGHT_IDX].q = 0.0
        _arm_pub.Write(_arm_cmd)
    print("[UnitreePub] Désactivé (weight=0).")
