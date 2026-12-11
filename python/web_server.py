"""Lightweight Web Table Server for Changsha Mahjong (Human vs AI & Multiplayer Rooms).

Zero extra Python dependencies beyond standard library + PyTorch + NumPy + csmj_core.
Supports:
- Instant 1-Human vs 3-AI play (default room)
- Shareable multi-human rooms (any mix of Human / ACH_BEST / ACH_EMA / PPO_v2 / Heuristic seats)
- Optional AI Advisor (Top-3 recommended actions + probabilities + Oracle Critic EV)
- Automatic JSONL replay logging of every completed round for offline analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import threading
import time
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
    from csmj_rl.model import ChangshaActorCritic, load_model_from_checkpoint
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    ChangshaActorCritic = object  # type: ignore[assignment,misc]
    load_model_from_checkpoint = None  # type: ignore[assignment]

import csmj_core

_no_grad = torch.no_grad() if torch is not None else (lambda fn: fn)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    s = float(np.sum(exps))
    return exps / s if s > 0.0 else np.full_like(exps, 1.0 / max(1, exps.size))


class OnnxPolicyModel:
    """Lightweight CPU ONNX Runtime inference wrapper (no PyTorch dependency)."""

    def __init__(self, path: Path, intra_threads: int = 2) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime is not installed")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        self.path = path
        self.sess = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._dummy_oo = np.zeros((1, 111, 27), dtype=np.float32)

    def actor_logits_np(self, actor_obs: np.ndarray) -> np.ndarray:
        ao = np.ascontiguousarray(actor_obs[None, :, :], dtype=np.float32)
        return self.sess.run(["logits"], {"actor_obs": ao, "oracle_obs": self._dummy_oo})[0][0]

    def actor_and_value_np(self, actor_obs: np.ndarray, oracle_obs: np.ndarray) -> tuple[np.ndarray, float]:
        ao = np.ascontiguousarray(actor_obs[None, :, :], dtype=np.float32)
        oo = np.ascontiguousarray(oracle_obs[None, :, :], dtype=np.float32)
        logits, val = self.sess.run(["logits", "value"], {"actor_obs": ao, "oracle_obs": oo})
        return logits[0], float(val[0])

SUIT_NAMES = ("万", "筒", "条")
CN_NUMS = ("一", "二", "三", "四", "五", "六", "七", "八", "九")


def tile_label(t: int) -> str:
    if t < 0 or t >= 27:
        return "?"
    return f"{CN_NUMS[t % 9]}{SUIT_NAMES[t // 9]}"


def action_label(a: int, target_tile: int | None = None) -> str:
    if 0 <= a < 27:
        return f"打 {tile_label(a)}"
    if a == 27:
        return f"左吃 {tile_label(target_tile)}" if target_tile is not None else "左吃"
    if a == 28:
        return f"中吃 {tile_label(target_tile)}" if target_tile is not None else "中吃"
    if a == 29:
        return f"右吃 {tile_label(target_tile)}" if target_tile is not None else "右吃"
    if a == 30:
        return f"碰 {tile_label(target_tile)}" if target_tile is not None else "碰"
    if 31 <= a < 58:
        return f"补张 {tile_label(a - 31)}"
    if 58 <= a < 85:
        return f"开杠 {tile_label(a - 58)}"
    if a == 85:
        return "胡牌"
    if a == 86:
        return "过"
    if a == 87:
        return "摸海底"
    return f"动作#{a}"


class ModelRegistry:
    """Holds loaded ActorCritic models (ONNX Runtime CPU or PyTorch GPU/CPU) for millisecond inference."""

    def __init__(
        self,
        device: object,
        runs_dir: Path,
        models_dir: Path | None = None,
        backend: str = "auto",
    ) -> None:
        self.device = device
        self.models: dict[str, object] = {}
        self.backends: dict[str, str] = {}
        self.labels: dict[str, str] = {
            "human": "真人玩家",
            "heuristic": "规则牌效机器",
        }
        self.short_names: dict[str, str] = {
            "human": "真人",
            "heuristic": "牌效机器",
        }
        self.descriptions: dict[str, str] = {
            "human": "由你本人或受邀好友手动操作该座位。",
            "heuristic": "纯数学计算五路线向听与进张，不懂读牌防守和主动漏胡，适合当固定实力标尺。",
        }

        candidates = [
            (
                "ach_v2_5m",
                "雀神 · 5M 旗舰",
                "雀神",
                "综合实力最强（5M 参数 / 95万局 ACH）：会主动漏胡等自摸、懂对手大胡警报防守，场均赢分最高。",
                runs_dir / "ach_v2_5m" / "rl_best.pt",
            ),
            (
                "ach_v2_ema",
                "稳健大师 · 5M",
                "稳健大师",
                "旗舰平滑均衡版（5M 参数 EMA）：时间平均策略，攻防节奏极稳、极难被针对剥削。",
                runs_dir / "ach_v2_5m" / "rl_ema_latest.pt",
            ),
            (
                "ach_best",
                "快攻高手 · 1.9M",
                "快攻高手",
                "轻量级快攻冠军（1.9M / 53万局 ACH）：吃碰极其积极、听牌极快，同时保留较高大胡转化率。",
                runs_dir / "ach_routeA_v1" / "rl_best.pt",
            ),
            (
                "ach_ema",
                "均衡高手 · 1.9M",
                "均衡高手",
                "轻量级平滑版（1.9M EMA）：比快攻高手略稳健，打法流畅、攻守均衡。",
                runs_dir / "ach_routeA_v1" / "rl_ema_latest.pt",
            ),
            (
                "ppo_v2",
                "铁壁防守 · 1.9M",
                "铁壁防守",
                "保守防守流（1.9M PPO 300轮）：放炮率全场最低，偏爱稳健小胡，极少送大炮。",
                runs_dir / "ppo_routeA_v2" / "rl_best.pt",
            ),
            (
                "bc",
                "入门学徒",
                "入门学徒",
                "纯行为克隆冷启动版：刚学会基础组牌与 258 做将，破绽较多，适合新手轻松练手。",
                runs_dir / "bc_routeA" / "bc_latest.pt",
            ),
        ]

        has_torch = torch is not None and load_model_from_checkpoint is not None
        has_cuda = has_torch and str(device).startswith("cuda")
        has_ort = ort is not None

        for key, label, short_name, desc, pt_path in candidates:
            onnx_path = (models_dir / f"{key}.onnx") if models_dir is not None else None
            onnx_exists = bool(onnx_path is not None and onnx_path.exists())
            pt_exists = pt_path.exists()

            chosen = None
            if backend == "onnx":
                if has_ort and onnx_exists:
                    chosen = "onnx"
            elif backend == "torch":
                if has_torch and pt_exists:
                    chosen = "torch"
            else:
                # auto: prefer PyTorch GPU when local CUDA + .pt exist; otherwise ONNX CPU; otherwise PyTorch CPU
                if has_cuda and pt_exists:
                    chosen = "torch"
                elif has_ort and onnx_exists:
                    chosen = "onnx"
                elif has_torch and pt_exists:
                    chosen = "torch"

            if chosen == "onnx" and onnx_path is not None:
                self.models[key] = OnnxPolicyModel(onnx_path)
                self.backends[key] = "onnx"
                self.labels[key] = label
                self.short_names[key] = short_name
                self.descriptions[key] = desc
                print(f"[WebServer] Loaded ONNX model '{key}' ({label}) from {onnx_path}")
            elif chosen == "torch":
                model, _ = load_model_from_checkpoint(str(pt_path), device)
                model.eval()
                self.models[key] = model
                self.backends[key] = f"torch:{device}"
                self.labels[key] = label
                self.short_names[key] = short_name
                self.descriptions[key] = desc
                print(f"[WebServer] Loaded PyTorch model '{key}' ({label}) from {pt_path}")

        if not self.models:
            print(
                "[WebServer] No neural models loaded (install onnxruntime + download ONNX weights, "
                "or provide PyTorch checkpoints); running in heuristic-only mode."
            )

        self.default_ai = (
            "ach_v2_5m" if "ach_v2_5m" in self.models else
            ("ach_best" if "ach_best" in self.models else (
                next(iter(self.models.keys())) if self.models else "heuristic"
            ))
        )
        active_be = self.backends.get(self.default_ai, "heuristic")
        print(f"[WebServer] Default AI opponent: {self.default_ai} (backend={active_be})")

    def available_controllers(self) -> list[dict[str, str]]:
        out = [{
            "id": "human",
            "label": self.labels["human"],
            "short_name": self.short_names["human"],
            "desc": self.descriptions["human"],
        }]
        out.extend(self.available_ai_controllers())
        return out

    def available_ai_controllers(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for k in ("ach_v2_5m", "ach_v2_ema", "ach_best", "ach_ema", "ppo_v2", "bc"):
            if k in self.models:
                out.append({
                    "id": k,
                    "label": self.labels[k],
                    "short_name": self.short_names[k],
                    "desc": self.descriptions[k],
                })
        out.append({
            "id": "heuristic",
            "label": self.labels["heuristic"],
            "short_name": self.short_names["heuristic"],
            "desc": self.descriptions["heuristic"],
        })
        return out

    @_no_grad
    def pick_action(self, model_key: str, game: csmj_core.PyGame, deterministic: bool = True) -> int:
        if model_key == "heuristic" or model_key not in self.models:
            return game.heuristic_action()
        model = self.models[model_key]
        _, actor_obs, _, mask = game.observe(-1)
        if isinstance(model, OnnxPolicyModel):
            raw_logits = model.actor_logits_np(actor_obs)
            masked = np.where(mask, raw_logits, -1e9)
            if deterministic:
                return int(np.argmax(masked))
            probs = _softmax_np(masked)
            return int(np.random.choice(len(probs), p=probs))
        ao = torch.from_numpy(actor_obs).unsqueeze(0).to(self.device)
        mk = torch.from_numpy(mask).unsqueeze(0).to(self.device)
        logits = model.actor(ao).float().masked_fill(~mk, -1e9)
        if deterministic:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    @_no_grad
    def advise(self, model_key: str, game: csmj_core.PyGame, viewer: int) -> dict:
        key = model_key if model_key in self.models else self.default_ai
        if key not in self.models:
            act = game.heuristic_action()
            return {"model": "heuristic", "oracle_ev_base": None, "top_actions": [{"action": act, "prob": 1.0, "label": action_label(act)}]}

        model = self.models[key]
        seat, actor_obs, oracle_obs, mask = game.observe(viewer)
        if seat < 0 or not mask.any():
            return {"model": self.labels.get(key, key), "oracle_ev_base": None, "top_actions": []}

        if isinstance(model, OnnxPolicyModel):
            raw_logits, raw_val = model.actor_and_value_np(actor_obs, oracle_obs)
            masked = np.where(mask, raw_logits, -1e9)
            probs = _softmax_np(masked)
            val = float(raw_val) * 7.0
        else:
            ao = torch.from_numpy(actor_obs).unsqueeze(0).to(self.device)
            oo = torch.from_numpy(oracle_obs).unsqueeze(0).to(self.device)
            mk = torch.from_numpy(mask).unsqueeze(0).to(self.device)
            logits = model.actor(ao).float().masked_fill(~mk, -1e9)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            val = float(model.critic_value(ao, oo).item()) * 7.0  # unscale back to base points

        state_obj = json.loads(game.state_json(viewer, False))
        t_list = state_obj.get("target_tiles", [])
        target_tile = t_list[0] if t_list else None

        legal_ids = [i for i, ok in enumerate(mask) if ok]
        legal_ids.sort(key=lambda i: float(probs[i]), reverse=True)
        top = [
            {
                "action": int(aid),
                "prob": round(float(probs[aid]), 4),
                "label": action_label(int(aid), target_tile),
            }
            for aid in legal_ids[:4]
        ]
        return {
            "model": self.labels.get(key, key),
            "oracle_ev_base": round(val, 2),
            "top_actions": top,
        }


def _sanitize_nickname(raw: str | None, fallback: str = "玩家") -> str:
    if not raw:
        return fallback
    cleaned = re.sub(r"[\r\n\t<>]", "", str(raw)).strip()
    if not cleaned:
        return fallback
    return cleaned[:16]


class Room:
    def __init__(
        self,
        room_id: str,
        registry: ModelRegistry,
        replay_path: Path,
        mode: str = "solo",
        host_nickname: str | None = None,
    ) -> None:
        self.room_id = room_id
        self.registry = registry
        self.replay_path = replay_path
        self.mode = mode  # "solo" or "friends"
        self.status = "playing" if mode == "solo" else "lobby"
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.version: int = 1
        self.dissolved: bool = False

        ai = registry.default_ai
        self.default_ai_fill: str = ai
        self.host_token: str | None = None
        self.seat_tokens: list[str | None] = [None, None, None, None]
        self.seat_nicknames: list[str | None] = [None, None, None, None]

        self.round_no: int = 0
        self.dealer: int = 0
        self.cum_base: list[int] = [0, 0, 0, 0]
        self.cum_eval: list[int] = [0, 0, 0, 0]
        self.game: csmj_core.PyGame | None = None
        self.events: list[dict] = []
        self.action_history: list[dict] = []
        self.saved_current_round: bool = False
        self.last_seed: int = 0
        self.last_discard: dict | None = None
        self.qishou_hus: list[dict] = []
        self.qishou_rewards: list[int] = [0, 0, 0, 0]
        self.qishou_visible_tiles: list[list[int]] = [[], [], [], []]
        self._qishou_previous_hands: list[list[int]] = []
        self._qishou_candidates: list[dict] = []
        self.qishou_choices: list[str] = ["none"] * 4
        self._qishou_deadline: float | None = None
        self._qishou_round_id: str = ""
        self._last_logged_kg_seq: int = 0
        self.turn_timeout_sec: float = 20.0
        self._turn_key: tuple | None = None
        self._turn_deadline: float | None = None

        # WebRTC voice chat state (friends mode)
        self.voice_peers: dict[str, dict] = {}
        self.rtc_signals: list[dict] = []
        self.rtc_next_id: int = 1
        self.rtc_cond = threading.Condition(self.lock)

        if mode == "friends":
            host_tok = secrets.token_urlsafe(24)
            nick = _sanitize_nickname(host_nickname, fallback="房主")
            self.host_token = host_tok
            self.seats = ["human", ai, ai, ai]
            self.seat_tokens = [host_tok, None, None, None]
            self.seat_nicknames = [nick, None, None, None]
            self.names = [
                f"南 · {nick}",
                self._ai_seat_name(1, ai),
                self._ai_seat_name(2, ai),
                self._ai_seat_name(3, ai),
            ]
            self.events = [{"seat": 0, "text": f"{nick} 创建了好友联机房 {room_id}，等待大家入座"}]
        else:
            self.seats = ["human", ai, ai, ai]
            self.names = [
                "你 (南)",
                self._ai_seat_name(1, ai),
                self._ai_seat_name(2, ai),
                self._ai_seat_name(3, ai),
            ]
            self.start_new_round(reset_scores=False)

    def _ai_seat_name(self, seat: int, controller: str) -> str:
        dir_lbl = ("南", "东", "北", "西")[seat]
        if controller == "human" and self.mode == "solo" and seat == 0:
            return f"你 ({dir_lbl})"
        lbl = self.registry.short_names.get(controller, self.registry.labels.get(controller, controller))
        return f"{dir_lbl} · {lbl}"

    def _prune_voice_peers_locked(self) -> bool:
        now = time.monotonic()
        stale = [pid for pid, p in self.voice_peers.items() if now - p.get("last_seen", 0.0) > 45.0]
        for pid in stale:
            self.voice_peers.pop(pid, None)
        return len(stale) > 0

    def _voice_peers_public_locked(self) -> list[dict]:
        self._prune_voice_peers_locked()
        out = [
            {
                "peer_id": p["peer_id"],
                "seat": p["seat"],
                "nickname": p["nickname"],
                "muted": bool(p.get("muted", False)),
            }
            for p in self.voice_peers.values()
        ]
        out.sort(key=lambda x: (x["seat"] if x["seat"] >= 0 else 99, x["peer_id"]))
        return out

    def voice_join(self, peer_id: str, nickname: str | None, muted: bool, token: str | None) -> tuple[bool, int, dict]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, {"ok": False, "message": "仅好友联机房支持语音通话"}
            pid = re.sub(r"[^A-Za-z0-9_-]", "", str(peer_id or ""))[:32]
            if not pid:
                pid = secrets.token_hex(8)
            seat = self.seat_for_token_locked(token)
            nick = (
                self.seat_nicknames[seat]
                if 0 <= seat < 4 and self.seat_nicknames[seat]
                else _sanitize_nickname(nickname, fallback="访客")
            )
            self.voice_peers[pid] = {
                "peer_id": pid,
                "seat": seat,
                "nickname": nick,
                "muted": bool(muted),
                "last_seen": time.monotonic(),
            }
            peers = self._voice_peers_public_locked()
            last_id = self.rtc_next_id - 1
            self._bump_version_locked()
            self.rtc_cond.notify_all()
            return True, 200, {"ok": True, "peer_id": pid, "peers": peers, "last_id": last_id}

    def voice_leave(self, peer_id: str) -> dict:
        with self.lock:
            removed = self.voice_peers.pop(str(peer_id or ""), None) is not None
            peers = self._voice_peers_public_locked()
            if removed:
                self._bump_version_locked()
                self.rtc_cond.notify_all()
            return {"ok": True, "peers": peers}

    def voice_mute(self, peer_id: str, muted: bool) -> dict:
        with self.lock:
            p = self.voice_peers.get(str(peer_id or ""))
            if p is not None:
                p["muted"] = bool(muted)
                p["last_seen"] = time.monotonic()
                self._bump_version_locked()
                self.rtc_cond.notify_all()
            return {"ok": True, "peers": self._voice_peers_public_locked()}

    def voice_send_signal(self, from_id: str, to_id: str, sig_type: str, payload: object) -> tuple[bool, int, dict]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, {"ok": False, "message": "仅好友联机房支持语音信令"}
            if from_id in self.voice_peers:
                self.voice_peers[from_id]["last_seen"] = time.monotonic()
            sig_id = self.rtc_next_id
            self.rtc_next_id += 1
            self.rtc_signals.append({
                "id": sig_id,
                "from": str(from_id),
                "to": str(to_id),
                "type": str(sig_type),
                "payload": payload,
                "ts": time.monotonic(),
            })
            if len(self.rtc_signals) > 240:
                self.rtc_signals = self.rtc_signals[-240:]
            self.rtc_cond.notify_all()
            return True, 200, {"ok": True, "id": sig_id}

    def voice_poll(self, peer_id: str, since_id: int, timeout: float = 15.0) -> dict:
        pid = str(peer_id or "")
        deadline = time.monotonic() + timeout
        with self.rtc_cond:
            if pid in self.voice_peers:
                self.voice_peers[pid]["last_seen"] = time.monotonic()
            while True:
                pruned = self._prune_voice_peers_locked()
                if pruned:
                    self._bump_version_locked()
                matched = [s for s in self.rtc_signals if s["id"] > since_id and s["to"] == pid]
                if matched or self.dissolved or pid not in self.voice_peers:
                    last_id = max([since_id] + [s["id"] for s in matched])
                    return {
                        "ok": True,
                        "dissolved": self.dissolved,
                        "signals": [
                            {"id": s["id"], "from": s["from"], "type": s["type"], "payload": s["payload"]}
                            for s in matched
                        ],
                        "peers": self._voice_peers_public_locked(),
                        "last_id": last_id,
                    }
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return {
                        "ok": True,
                        "dissolved": self.dissolved,
                        "signals": [],
                        "peers": self._voice_peers_public_locked(),
                        "last_id": since_id,
                    }
                self.rtc_cond.wait(timeout=min(rem, 5.0))

    def _bump_version_locked(self) -> None:
        self.version += 1
        self.cond.notify_all()

    def wait_for_version(self, since_version: int, timeout: float = 15.0) -> tuple[int, bool]:
        with self.cond:
            if self.version <= since_version and not self.dissolved:
                self.cond.wait(timeout=timeout)
            return self.version, self.dissolved

    def seat_for_token_locked(self, token: str | None) -> int:
        if not token:
            return -1
        for i, tok in enumerate(self.seat_tokens):
            if tok is not None and secrets.compare_digest(tok, token):
                return i
        return -1

    def is_host_locked(self, token: str | None) -> bool:
        return bool(token and self.host_token and secrets.compare_digest(token, self.host_token))

    def set_seat(
        self,
        seat: int,
        controller: str,
        name: str | None = None,
        token: str | None = None,
    ) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode == "friends":
                if not self.is_host_locked(token):
                    return False, 403, "只有房主可以配置空位 AI"
                if controller == "human" or controller not in self.registry.labels:
                    return False, 400, f"无效的 AI 模型: {controller}"
                if seat == -1:
                    self.default_ai_fill = controller
                    for i in range(4):
                        if self.seat_tokens[i] is None:
                            self.seats[i] = controller
                            self.names[i] = self._ai_seat_name(i, controller)
                    if self.status == "playing":
                        self._advance_ai_locked()
                    self._bump_version_locked()
                    return True, 200, "ok"
                if seat < 0 or seat > 3:
                    return False, 400, "无效的座位号"
                if self.seat_tokens[seat] is not None:
                    return False, 409, "该座位已有真人入座，请先移出该玩家"
                self.seats[seat] = controller
                self.names[seat] = self._ai_seat_name(seat, controller)
                if self.status == "playing":
                    self._advance_ai_locked()
                self._bump_version_locked()
                return True, 200, "ok"

            if seat < 0 or seat > 3:
                return False, 400, "无效的座位号"
            self.seats[seat] = controller
            if name:
                self.names[seat] = name
            else:
                self.names[seat] = self._ai_seat_name(seat, controller)
            self._advance_ai_locked()
            self._bump_version_locked()
            return True, 200, "ok"

    def sit_seat(
        self,
        seat: int,
        nickname: str | None,
        token: str | None = None,
    ) -> tuple[bool, int, str, str, int]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, "单人练习房无需入座", "", -1
            if self.status != "lobby":
                return False, 409, "牌局已开始，请等房主返回大厅后再入座", "", -1
            if seat < 0 or seat > 3:
                return False, 400, "无效的座位号", "", -1

            prev_seat = self.seat_for_token_locked(token)
            existing = self.seat_tokens[seat]
            if existing is not None and (not token or not secrets.compare_digest(existing, token)):
                occ_name = self.seat_nicknames[seat] or "其他玩家"
                return False, 409, f"该座位已被 {occ_name} 占用", "", -1

            clean_nick = _sanitize_nickname(nickname, fallback=f"玩家{seat + 1}")
            if token and (prev_seat >= 0 or self.is_host_locked(token)):
                assigned_token = token
            else:
                assigned_token = secrets.token_urlsafe(24)

            if prev_seat >= 0 and prev_seat != seat:
                self.seat_tokens[prev_seat] = None
                self.seat_nicknames[prev_seat] = None
                self.seats[prev_seat] = self.default_ai_fill
                self.names[prev_seat] = self._ai_seat_name(prev_seat, self.default_ai_fill)

            dir_lbl = ("南", "东", "北", "西")[seat]
            self.seats[seat] = "human"
            self.seat_tokens[seat] = assigned_token
            self.seat_nicknames[seat] = clean_nick
            self.names[seat] = f"{dir_lbl} · {clean_nick}"
            self.events.append({"seat": seat, "text": f"{clean_nick} 坐上了 {dir_lbl} 位"})
            if len(self.events) > 40:
                self.events = self.events[-40:]
            self._bump_version_locked()
            return True, 200, "ok", assigned_token, seat

    def _is_round_finished_locked(self) -> bool:
        if self.status == "lobby" or self.game is None:
            return True
        st = json.loads(self.game.state_json(0, False))
        return bool(st.get("is_terminal", False))

    def leave_seat(self, token: str | None) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, "单人练习房不支持离座"
            if not self._is_round_finished_locked():
                return False, 409, "牌局进行中无法离座，请等本局结束"
            s = self.seat_for_token_locked(token)
            if s < 0:
                return False, 400, "你当前未入座"
            nick = self.seat_nicknames[s] or "玩家"
            self.seat_tokens[s] = None
            self.seat_nicknames[s] = None
            self.seats[s] = self.default_ai_fill
            self.names[s] = self._ai_seat_name(s, self.default_ai_fill)
            self.events.append({"seat": s, "text": f"{nick} 离开了座位"})
            self._bump_version_locked()
            return True, 200, "ok"

    def exit_room(self, token: str | None) -> tuple[bool, int, str, bool]:
        """Leave seat and exit the friends room (allowed in lobby or after round ends)."""
        with self.lock:
            if self.mode != "friends":
                return False, 400, "单人练习房无需退出", False
            if not self._is_round_finished_locked():
                return False, 409, "本局尚未结束，请打完本局结算后再退出房间", False

            s = self.seat_for_token_locked(token)
            was_host = self.is_host_locked(token)
            nick = (self.seat_nicknames[s] if s >= 0 else None) or ("房主" if was_host else "旁观者")

            if s >= 0:
                self.seat_tokens[s] = None
                self.seat_nicknames[s] = None
                self.seats[s] = self.default_ai_fill
                self.names[s] = self._ai_seat_name(s, self.default_ai_fill)

            remaining_humans = [i for i in range(4) if self.seat_tokens[i] is not None]
            if not remaining_humans:
                self.dissolved = True
                self._bump_version_locked()
                return True, 200, "房间已解散", True

            if was_host:
                new_host_seat = remaining_humans[0]
                self.host_token = self.seat_tokens[new_host_seat]
                new_host_nick = self.seat_nicknames[new_host_seat] or f"玩家{new_host_seat + 1}"
                self.events.append({
                    "seat": new_host_seat,
                    "text": f"{nick} 退出了房间，房主已自动移交给 {new_host_nick}",
                })
            elif s >= 0:
                dir_lbl = ("南", "东", "北", "西")[s]
                self.events.append({
                    "seat": s,
                    "text": f"{nick} 退出了房间，{dir_lbl}位已由 AI 补位",
                })

            if len(self.events) > 40:
                self.events = self.events[-40:]
            self._bump_version_locked()
            return True, 200, "已退出房间", False

    def kick_seat(self, target_seat: int, token: str | None) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, "单人练习房不支持踢人"
            if not self.is_host_locked(token):
                return False, 403, "只有房主可以移出玩家"
            if self.status != "lobby":
                return False, 409, "请先返回准备大厅再调整座位"
            if target_seat < 0 or target_seat > 3:
                return False, 400, "无效的座位号"
            if self.seat_tokens[target_seat] is None:
                return True, 200, "ok"
            nick = self.seat_nicknames[target_seat] or "玩家"
            self.seat_tokens[target_seat] = None
            self.seat_nicknames[target_seat] = None
            self.seats[target_seat] = self.default_ai_fill
            self.names[target_seat] = self._ai_seat_name(target_seat, self.default_ai_fill)
            self.events.append({"seat": target_seat, "text": f"房主将 {nick} 移出了座位"})
            self._bump_version_locked()
            return True, 200, "ok"

    def start_friends_game(self, token: str | None) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, "仅好友联机房需要发牌开局"
            if not self.is_host_locked(token):
                return False, 403, "只有房主可以开始发牌"
            self.status = "playing"
            self._start_new_round_locked(reset_scores=False)
            return True, 200, "ok"

    def back_to_lobby(self, token: str | None) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode != "friends":
                return False, 400, "仅好友联机房支持返回大厅"
            if not self.is_host_locked(token):
                return False, 403, "只有房主可以返回准备大厅"
            self.status = "lobby"
            self.events.append({"seat": 0, "text": "房主返回了准备大厅，可重新换座或邀请好友"})
            self._bump_version_locked()
            return True, 200, "ok"

    def _start_new_round_locked(self, reset_scores: bool = False, seed: int | None = None) -> None:
        if reset_scores:
            self.cum_base = [0, 0, 0, 0]
            self.cum_eval = [0, 0, 0, 0]
            self.round_no = 0
            self.dealer = 0
        self.round_no += 1
        self.last_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
        self.game = csmj_core.PyGame(seed=self.last_seed, dealer=self.dealer)
        init_st = json.loads(self.game.state_json(0, True))
        self._qishou_candidates = list(init_st.get("qishou_hus", []))
        self._qishou_round_id = secrets.token_urlsafe(12)
        self.qishou_hus = [{"count": 0, "patterns": [], "revealed_tiles": []} for _ in range(4)]
        self.qishou_rewards = [0] * 4
        self.qishou_visible_tiles = [[], [], [], []]
        self.qishou_choices = ["pending" if q.get("count", 0) > 0 else "none" for q in self._qishou_candidates]
        self._qishou_deadline = time.monotonic() + 20.0 if "pending" in self.qishou_choices else None
        self._qishou_previous_hands = init_st["hands"] if self._qishou_deadline is not None else []
        self._last_logged_kg_seq = 0

        self.events = [{"seat": self.dealer, "text": f"第 {self.round_no} 局开始，{self.names[self.dealer]} 坐庄"}]
        self.action_history = []
        self.saved_current_round = False
        self.last_discard = None
        self._turn_key = None
        self._turn_deadline = None
        self._advance_ai_locked()
        self._sync_turn_timer_locked()
        self._bump_version_locked()

    def _choose_qishou_locked(self, seat: int, claim: bool) -> None:
        self.qishou_choices[seat] = "hu" if claim else "pass"
        if not claim:
            # Keep the declined pattern and proof tiles private.
            return
        q = self._qishou_candidates[seat]
        self.qishou_hus[seat] = q
        self.qishou_visible_tiles[seat] = list(q["revealed_tiles"])
        per_loser = 2 * int(q["count"])
        for p in range(4):
            reward = 3 * per_loser if p == seat else -per_loser
            self.qishou_rewards[p] += reward
            self.cum_base[p] += reward
            self.cum_eval[p] += reward
        pats = " + ".join(q["patterns"])
        self.events.append({
            "seat": seat, "seq": 0, "kind": "qishou",
            "patterns": list(q["patterns"]), "revealed_tiles": list(q["revealed_tiles"]),
            "text": f"🎊 起手胡！{self.names[seat]}【{pats}】(+{3 * per_loser}分)",
        })

    def submit_qishou_choice(self, seat: int, claim: bool, round_id: str, token: str | None = None) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode == "friends" and (seat < 0 or self.seat_for_token_locked(token) != seat):
                return False, 403, "身份验证失败：无权代该座位操作"
            self._check_turn_timeout_locked()
            if self.status != "playing" or round_id != self._qishou_round_id:
                return False, 409, "起手胡选择已过期"
            if seat not in range(4) or self.seats[seat] != "human":
                return False, 403, "该座位无法提交真人操作"
            choice = "hu" if claim else "pass"
            if self.qishou_choices[seat] == choice:
                return True, 200, "ok"
            if self.qishou_choices[seat] != "pending":
                return False, 409, "该座位已完成起手胡选择"
            self._choose_qishou_locked(seat, claim)
            if "pending" not in self.qishou_choices:
                self._qishou_deadline = None
            self._advance_ai_locked()
            self._sync_turn_timer_locked()
            self._bump_version_locked()
            return True, 200, "ok"

    def start_new_round(
        self,
        reset_scores: bool = False,
        seed: int | None = None,
        token: str | None = None,
    ) -> tuple[bool, int, str]:
        with self.lock:
            if self.mode == "friends" and not self.is_host_locked(token):
                return False, 403, "只有房主可以开下一局或重置积分"
            self.status = "playing"
            self._start_new_round_locked(reset_scores=reset_scores, seed=seed)
            return True, 200, "ok"

    def submit_human_action(
        self,
        seat: int,
        action_id: int,
        token: str | None = None,
    ) -> tuple[bool, int, str]:
        with self.lock:
            self._check_turn_timeout_locked()
            if "pending" in self.qishou_choices:
                return False, 409, "请先完成起手胡选择"
            if self.mode == "friends":
                if self.status != "playing":
                    return False, 400, "牌局尚未开始"
                auth_seat = self.seat_for_token_locked(token)
                if auth_seat < 0 or auth_seat != seat:
                    return False, 403, "身份验证失败：无权代该座位出牌"
            if self.game is None:
                return False, 400, "No active game"
            st = json.loads(self.game.state_json(seat, False))
            if st["is_terminal"]:
                return False, 400, "Round already finished"
            if st["current_player"] != seat:
                return False, 400, f"Not seat {seat}'s turn (current={st['current_player']})"
            if self.seats[seat] != "human":
                return False, 400, f"Seat {seat} is controlled by {self.seats[seat]}"
            if 0 <= action_id < csmj_core.NUM_TILE_TYPES and 86 in st["legal_actions"]:
                return False, 409, "请先选择操作或点「过」"

            target_tile = st["target_tiles"][0] if st["target_tiles"] else None
            ok = self.game.step(action_id)
            if not ok:
                return False, 400, f"Illegal action {action_id}"

            self._record_event(seat, action_id, target_tile, st)
            self._check_terminal_locked()
            self._advance_ai_locked()
            self._sync_turn_timer_locked()
            self._bump_version_locked()
            return True, 200, "ok"

    def _sync_turn_timer_locked(self) -> None:
        if "pending" in self.qishou_choices or self.mode != "friends" or self.status != "playing" or self.game is None:
            self._turn_key = None
            self._turn_deadline = None
            return
        st = json.loads(self.game.state_json(-1, False))
        cur = int(st.get("current_player", -1))
        if st.get("is_terminal") or cur < 0 or self.seats[cur] != "human":
            self._turn_key = None
            self._turn_deadline = None
            return
        key = (self.round_no, st.get("turn_count", 0), st.get("phase", ""), cur)
        if key != self._turn_key:
            self._turn_key = key
            self._turn_deadline = time.monotonic() + self.turn_timeout_sec

    def _check_turn_timeout_locked(self) -> None:
        if self.status != "playing":
            return
        if self._qishou_deadline is not None:
            if time.monotonic() >= self._qishou_deadline:
                for seat, choice in enumerate(self.qishou_choices):
                    if choice == "pending":
                        self._choose_qishou_locked(seat, False)
                self._qishou_deadline = None
                self._advance_ai_locked()
                self._sync_turn_timer_locked()
                self._bump_version_locked()
            return
        self._sync_turn_timer_locked()
        if self._turn_deadline is None or time.monotonic() < self._turn_deadline:
            return
        if self.game is None or self.status != "playing":
            return
        st_pub = json.loads(self.game.state_json(-1, False))
        cur = int(st_pub.get("current_player", -1))
        if st_pub.get("is_terminal") or cur < 0 or self.seats[cur] != "human":
            self._turn_key = None
            self._turn_deadline = None
            return
        st = json.loads(self.game.state_json(cur, False))
        legal = st.get("legal_actions", [])
        if not legal:
            return
        phase = st.get("phase", "")
        just_drew = st.get("just_drew")
        if phase != "play_turn" and 86 in legal:
            act = 86  # Timeout during response -> Pass
        elif just_drew is not None and just_drew in legal:
            act = int(just_drew)  # Standard Mahjong timeout -> discard drawn tile
        else:
            discards = [a for a in legal if 0 <= a < 27]
            act = int(discards[-1]) if discards else int(legal[0])

        target_tile = st["target_tiles"][0] if st["target_tiles"] else None
        ok = self.game.step(act)
        if ok:
            self._record_event(cur, act, target_tile, st, timeout_auto=True)
            self._check_terminal_locked()
            self._advance_ai_locked()
            self._sync_turn_timer_locked()
            self._bump_version_locked()

    def check_timeout(self) -> None:
        if self.status != "playing":
            return
        with self.lock:
            self._check_turn_timeout_locked()

    def _record_event(
        self,
        seat: int,
        action_id: int,
        target_tile: int | None,
        state_before: dict,
        timeout_auto: bool = False,
    ) -> None:
        lbl = action_label(action_id, target_tile)
        self.action_history.append({"seat": seat, "action": action_id, "label": lbl})
        if 0 <= action_id < 27:
            self.last_discard = {
                "seat": seat,
                "tile": action_id,
                "name": self.names[seat],
                "claimed": False,
                "seq": len(self.action_history),
            }
        elif action_id in (27, 28, 29, 30, 85) or (31 <= action_id < 85):
            if self.last_discard is not None:
                self.last_discard["claimed"] = True
        # Detect newly flipped KaiGang 2-tile event (works both immediately and after QiangGang Pass)
        new_kg: dict | None = None
        if self.game is not None:
            st_after = json.loads(self.game.state_json(-1, bool(self._qishou_previous_hands)))
            if self._qishou_previous_hands:
                # Show the opening proof for four discards. Removed tiles stay hidden
                # even if another copy of the same tile is drawn later.
                if st_after["is_terminal"] or st_after["turn_count"] >= 4:
                    self.qishou_visible_tiles = [[], [], [], []]
                    self._qishou_previous_hands = []
                else:
                    for p, hand in enumerate(st_after["hands"]):
                        removed = Counter(self._qishou_previous_hands[p]) - Counter(hand)
                        remaining = Counter(self.qishou_visible_tiles[p]) - removed
                        self.qishou_visible_tiles[p] = sorted(remaining.elements())
                    self._qishou_previous_hands = st_after["hands"]
            kg = st_after.get("last_kai_gang")
            if isinstance(kg, dict) and int(kg.get("seq", 0)) > self._last_logged_kg_seq:
                self._last_logged_kg_seq = int(kg["seq"])
                new_kg = kg

        # Skip noisy Pass logs in UI ticker unless it's Hu-pass or Sea-pass
        if action_id != 86:
            suffix = " (超时自动)" if timeout_auto else ""
            if 0 <= action_id < 27:
                kind = "discard"
                ev_tile = action_id
            elif action_id in (27, 28, 29):
                kind = "chi"
                ev_tile = target_tile
            elif action_id == 30:
                kind = "peng"
                ev_tile = target_tile
            elif 31 <= action_id < 58:
                kind = "bu"
                ev_tile = action_id - 31
            elif 58 <= action_id < 85:
                kind = "gang"
                ev_tile = action_id - 58
            elif action_id == 85:
                kind = "hu"
                ev_tile = target_tile
            elif action_id == 87:
                kind = "haidi"
                ev_tile = None
            else:
                kind = "other"
                ev_tile = target_tile
            ev_obj: dict = {
                "seat": seat,
                "seq": len(self.action_history),
                "kind": kind,
                "action": action_id,
                "tile": ev_tile,
                "text": f"{self.names[seat]} {lbl}{suffix}",
            }
            if kind == "hu":
                phase = state_before["phase"]
                if phase == "play_turn":
                    ev_obj["voice"] = "haidi_hu" if state_before.get("is_sea_draw") else "zimo"
                else:
                    ev_obj["voice"] = {
                        "respond_qiang_gang": "qiang_gang",
                        "respond_gang_pao": "gang_pao",
                        "respond_kai_gang_self": "gang_kai",
                    }.get(phase, "hu")
            if new_kg is not None and kind == "gang" and int(new_kg["seat"]) == seat:
                f0, f1 = int(new_kg["flipped"][0]), int(new_kg["flipped"][1])
                ev_obj["flipped"] = [f0, f1]
                ev_obj["text"] += f" → 翻出【{tile_label(f0)}】【{tile_label(f1)}】"
                new_kg = None
            self.events.append(ev_obj)

        if new_kg is not None:
            kg_seat = int(new_kg["seat"])
            kg_tile = int(new_kg["gang_tile"])
            f0, f1 = int(new_kg["flipped"][0]), int(new_kg["flipped"][1])
            self.events.append({
                "seat": kg_seat,
                "seq": len(self.action_history),
                "kind": "gang_flip",
                "action": 58 + kg_tile,
                "tile": kg_tile,
                "flipped": [f0, f1],
                "text": f"{self.names[kg_seat]} 开杠 {tile_label(kg_tile)} → 翻出【{tile_label(f0)}】【{tile_label(f1)}】",
            })

        if len(self.events) > 40:
            self.events = self.events[-40:]

    def _advance_ai_locked(self) -> None:
        if self.game is None:
            return
        for seat, choice in enumerate(self.qishou_choices):
            if choice == "pending" and self.seats[seat] != "human":
                self._choose_qishou_locked(seat, True)
        if "pending" in self.qishou_choices:
            return
        self._qishou_deadline = None
        guard = 0
        while guard < 400:
            guard += 1
            st = json.loads(self.game.state_json(-1, False))
            if st["is_terminal"]:
                self._check_terminal_locked()
                break
            cur = st["current_player"]
            if cur < 0 or self.seats[cur] == "human":
                break
            ctrl = self.seats[cur]
            target_tile = st["target_tiles"][0] if st["target_tiles"] else None
            act = self.registry.pick_action(ctrl, self.game, deterministic=True)
            ok = self.game.step(act)
            if not ok:
                # Fallback to heuristic if anything unexpected occurs
                act = self.game.heuristic_action()
                self.game.step(act)
            self._record_event(cur, act, target_tile, st)
            self._check_terminal_locked()

    def _check_terminal_locked(self) -> None:
        if self.game is None or self.saved_current_round:
            return
        st = json.loads(self.game.state_json(0, True))
        if not st["is_terminal"]:
            return
        self.saved_current_round = True
        outcome = st["outcome"]
        for p in range(4):
            self.cum_base[p] += int(outcome["base_rewards"][p])
            self.cum_eval[p] += int(outcome["eval_rewards"][p])

        # Next dealer rule: winner becomes dealer; multi-Hu -> loser becomes dealer; draw -> keep/rotate
        if not outcome["is_draw"]:
            if len(outcome["winners"]) == 1:
                self.dealer = int(outcome["winners"][0])
            elif outcome["loser"] is not None:
                self.dealer = int(outcome["loser"])
        else:
            self.dealer = (self.dealer + 1) % 4

        # Persist human-vs-AI replay record
        try:
            self.replay_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "room_id": self.room_id,
                "round_no": self.round_no,
                "seed": self.last_seed,
                "seats": self.seats,
                "names": self.names,
                "actions": self.action_history,
                "qishou_hus": self.qishou_hus,
                "qishou_rewards": self.qishou_rewards,
                "qishou_choices": self.qishou_choices,
                "outcome": outcome,
            }
            with open(self.replay_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as exc:
            print(f"[WebServer] Warning: failed to save replay: {exc}")

    def hint_allowed_locked(self) -> bool:
        if self.mode != "solo":
            return False
        return sum(1 for c in self.seats if c == "human") == 1

    def snapshot_for(
        self,
        viewer: int,
        reveal_all: bool = False,
        token: str | None = None,
    ) -> dict:
        with self.lock:
            if self.status == "playing":
                self._check_turn_timeout_locked()

            if self.mode == "friends":
                my_seat = self.seat_for_token_locked(token)
                is_host = self.is_host_locked(token)
                effective_viewer = my_seat  # -1 for spectator / unseated visitor
                effective_reveal = False  # Never allow reveal_all in friends mode
            else:
                my_seat = viewer if 0 <= viewer < 4 else 0
                is_host = True
                effective_viewer = my_seat
                effective_reveal = reveal_all

            game_state: dict | None = None
            turn_remaining_sec: float | None = None
            if self.game is not None:
                csmj_viewer = effective_viewer if effective_viewer >= 0 else 0
                game_state = json.loads(self.game.state_json(csmj_viewer, effective_reveal))
                raw_cur = int(game_state.get("current_player", -1))
                raw_phase = str(game_state.get("phase", ""))
                is_term = bool(game_state.get("is_terminal", False))

                # Compute turn remaining seconds (without leaking responder identity!)
                if (
                    self.mode == "friends"
                    and self.status == "playing"
                    and not is_term
                    and self._turn_deadline is not None
                ):
                    if raw_phase == "play_turn" or raw_cur == effective_viewer:
                        turn_remaining_sec = round(max(0.0, self._turn_deadline - time.monotonic()), 2)

                # Defense-in-depth anti-peeking & anti-leak scrub for friends mode
                if self.mode == "friends" and not is_term:
                    hands = game_state.get("hands", [None, None, None, None])
                    for p in range(4):
                        if p != effective_viewer:
                            hands[p] = None
                    game_state["hands"] = hands
                    if effective_viewer < 0 or raw_cur != effective_viewer:
                        game_state["legal_actions"] = []
                        game_state["just_drew"] = None
                    # Hide who is being prompted during response phases (吃/碰/杠/胡/海底)
                    if raw_phase != "play_turn" and raw_cur != effective_viewer:
                        game_state["current_player"] = -1

                # Publish only declared opening Hu, including the nested engine state.
                game_state["qishou_hus"] = self.qishou_hus
                game_state["qishou_rewards"] = self.qishou_rewards
                if "pending" in self.qishou_choices:
                    game_state.update(phase="qishou", current_player=-1, legal_actions=[], just_drew=None)
                    if my_seat >= 0 and self.qishou_choices[my_seat] == "pending":
                        turn_remaining_sec = round(max(0.0, self._qishou_deadline - time.monotonic()), 2)

            seat_info = [
                {
                    "seat": i,
                    "controller": self.seats[i],
                    "controller_label": self.registry.labels.get(self.seats[i], self.seats[i]),
                    "controller_desc": self.registry.descriptions.get(self.seats[i], ""),
                    "occupied": self.seat_tokens[i] is not None,
                    "nickname": self.seat_nicknames[i],
                    "is_host": bool(
                        self.seat_tokens[i]
                        and self.host_token
                        and secrets.compare_digest(self.seat_tokens[i], self.host_token)
                    ),
                    "is_me": (self.mode == "friends" and i == my_seat),
                }
                for i in range(4)
            ]

            return {
                "room_id": self.room_id,
                "version": self.version,
                "mode": self.mode,
                "status": self.status,
                "round_no": self.round_no,
                "viewer": effective_viewer,
                "my_seat": my_seat,
                "is_host": is_host,
                "default_ai_fill": self.default_ai_fill,
                "seat_info": seat_info,
                "seats": self.seats,
                "names": self.names,
                "cum_base": self.cum_base,
                "cum_eval": self.cum_eval,
                "qishou_hus": self.qishou_hus,
                "qishou_rewards": self.qishou_rewards,
                "events": self.events[-18:],
                "last_discard": self.last_discard,
                "turn_timeout_sec": self.turn_timeout_sec,
                "turn_remaining_sec": turn_remaining_sec,
                "qishou_visible_tiles": self.qishou_visible_tiles,
                "qishou_waiting": "pending" in self.qishou_choices,
                "qishou_round_id": self._qishou_round_id,
                "qishou_offer": self._qishou_candidates[effective_viewer]["patterns"]
                    if effective_viewer >= 0 and self.qishou_choices[effective_viewer] == "pending" else [],
                "controllers": self.registry.available_controllers(),
                "ai_controllers": self.registry.available_ai_controllers(),
                "default_ai_label": self.registry.labels.get(self.registry.default_ai, "AI 顾问"),
                "hint_allowed": self.hint_allowed_locked(),
                "voice_peers": self._voice_peers_public_locked() if self.mode == "friends" else [],
                "state": game_state,
            }

    def hint_for(self, viewer: int, advisor_key: str) -> tuple[bool, dict]:
        with self.lock:
            if "pending" in self.qishou_choices or not self.hint_allowed_locked() or self.game is None:
                return False, {
                    "allowed": False,
                    "error": "好友联机房间已禁用 AI 建议（仅单人练习 1 真人 vs 3 AI 模式可用）",
                    "oracle_ev_base": None,
                    "top_actions": [],
                }
            res = self.registry.advise(advisor_key, self.game, viewer)
            res["allowed"] = True
            return True, res


class ServerApp:
    def __init__(self, registry: ModelRegistry, static_dir: Path, replay_path: Path) -> None:
        self.registry = registry
        self.static_dir = static_dir
        self.replay_path = replay_path
        self.rooms_lock = threading.Lock()
        self.rooms: dict[str, Room] = {}
        self.get_room("SOLO")
        self._watchdog = threading.Thread(target=self._timeout_watchdog_loop, daemon=True)
        self._watchdog.start()

    def _timeout_watchdog_loop(self) -> None:
        while True:
            time.sleep(0.5)
            with self.rooms_lock:
                rooms = list(self.rooms.values())
            for r in rooms:
                try:
                    r.check_timeout()
                except Exception:
                    pass

    def get_room(self, room_id: str) -> Room | None:
        rid = (room_id or "SOLO").strip().upper()[:24]
        with self.rooms_lock:
            if rid == "SOLO" and rid not in self.rooms:
                self.rooms[rid] = Room("SOLO", self.registry, self.replay_path, mode="solo")
            return self.rooms.get(rid)

    def remove_room(self, room_id: str) -> None:
        rid = (room_id or "").strip().upper()[:24]
        if rid == "SOLO":
            return
        with self.rooms_lock:
            self.rooms.pop(rid, None)

    def create_friends_room(self, host_nickname: str | None = None) -> Room:
        with self.rooms_lock:
            for _ in range(32):
                rid = f"CSMJ-{random.randint(1000, 9999)}"
                if rid not in self.rooms:
                    room = Room(
                        rid,
                        self.registry,
                        self.replay_path,
                        mode="friends",
                        host_nickname=host_nickname,
                    )
                    self.rooms[rid] = room
                    return room
            rid = f"CSMJ-{secrets.token_hex(3).upper()}"
            room = Room(
                rid,
                self.registry,
                self.replay_path,
                mode="friends",
                host_nickname=host_nickname,
            )
            self.rooms[rid] = room
            return room


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(app: ServerApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            pass  # Quiet per-poll logs

        def _send_json(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            if not body:
                return {}
            return json.loads(body.decode("utf-8"))

        def _extract_token(self, qs: dict | None = None, data: dict | None = None) -> str | None:
            hdr = self.headers.get("X-Player-Token")
            if hdr:
                return hdr.strip()
            if data and data.get("token"):
                return str(data["token"]).strip()
            if qs and qs.get("token"):
                return str(qs["token"][0]).strip()
            return None

        def _serve_index_html(self) -> None:
            html_path = app.static_dir / "index.html"
            data = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html" or re.fullmatch(r"/join/[A-Za-z0-9_-]{2,24}/?", path):
                self._serve_index_html()
                return

            if path.startswith("/static/audio/") and path.endswith((".mp3", ".wav")):
                rel = path[len("/static/audio/"):]
                if ".." not in rel and not rel.startswith("/"):
                    audio_path = (app.static_dir / "audio" / rel).resolve()
                    audio_root = (app.static_dir / "audio").resolve()
                    if audio_path.is_relative_to(audio_root) and audio_path.is_file():
                        data = audio_path.read_bytes()
                        self.send_response(HTTPStatus.OK)
                        content_type = "audio/wav" if path.endswith(".wav") else "audio/mpeg"
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Cache-Control", "public, max-age=604800")
                        self.end_headers()
                        self.wfile.write(data)
                        return
                self._send_json({"error": "Audio asset not found"}, status=404)
                return

            if path.startswith("/static/tiles/") and path.endswith(".svg"):
                fname = Path(path).name
                svg_path = app.static_dir / "tiles" / fname
                if svg_path.exists() and svg_path.is_file():
                    data = svg_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json({"error": "Tile asset not found"}, status=404)
                return

            if path == "/api/state":
                room_id = qs.get("room", ["SOLO"])[0]
                viewer = int(qs.get("seat", ["0"])[0])
                reveal = qs.get("reveal", ["0"])[0] == "1"
                wait_raw = qs.get("wait_since", [None])[0]
                since_raw = qs.get("since_version", [None])[0]
                token = self._extract_token(qs=qs)
                room = app.get_room(room_id)
                if room is None:
                    self._send_json({"error": f"房间 {room_id} 不存在或已解散", "code": "ROOM_NOT_FOUND"}, status=404)
                    return

                # Standard HTTP Long-Polling (100% proxy/Cloudflare-safe with exact Content-Length)
                if wait_raw is not None:
                    try:
                        wait_ver = int(wait_raw)
                        room.check_timeout()
                        ver, dissolved = room.wait_for_version(wait_ver, timeout=18.0)
                        if dissolved:
                            self._send_json({"error": f"房间 {room_id} 已解散", "code": "ROOM_NOT_FOUND"}, status=404)
                            return
                        if ver == wait_ver:
                            self._send_json({"unchanged": True, "version": ver})
                            return
                    except ValueError:
                        pass

                if since_raw is not None:
                    try:
                        since_ver = int(since_raw)
                        room.check_timeout()
                        if room.version == since_ver:
                            self._send_json({"unchanged": True, "version": room.version})
                            return
                    except ValueError:
                        pass

                self._send_json(room.snapshot_for(viewer, reveal_all=reveal, token=token))
                return

            if path == "/api/stream":
                room_id = qs.get("room", ["SOLO"])[0]
                viewer = int(qs.get("seat", ["0"])[0])
                reveal = qs.get("reveal", ["0"])[0] == "1"
                token = self._extract_token(qs=qs)
                room = app.get_room(room_id)
                if room is None:
                    self._send_json({"error": f"房间 {room_id} 不存在或已解散", "code": "ROOM_NOT_FOUND"}, status=404)
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                self.close_connection = True

                try:
                    snap = room.snapshot_for(viewer, reveal_all=reveal, token=token)
                    last_ver = int(snap["version"])
                    payload = json.dumps(snap, ensure_ascii=False)
                    self.wfile.write(f"event: state\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()

                    while True:
                        ver, dissolved = room.wait_for_version(last_ver, timeout=15.0)
                        if dissolved:
                            self.wfile.write(b'event: dissolved\ndata: {"code":"ROOM_NOT_FOUND"}\n\n')
                            self.wfile.flush()
                            break
                        if ver != last_ver:
                            snap = room.snapshot_for(viewer, reveal_all=reveal, token=token)
                            last_ver = int(snap["version"])
                            payload = json.dumps(snap, ensure_ascii=False)
                            self.wfile.write(f"event: state\ndata: {payload}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        else:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                return

            if path == "/api/voice/poll":
                room_id = qs.get("room", [""])[0]
                peer_id = qs.get("peer_id", [""])[0]
                since_id = int(qs.get("since", ["0"])[0] or "0")
                room = app.get_room(room_id)
                if room is None:
                    self._send_json({"ok": False, "dissolved": True, "signals": [], "peers": []}, status=404)
                    return
                self._send_json(room.voice_poll(peer_id, since_id, timeout=15.0))
                return

            if path == "/api/hint":
                room_id = qs.get("room", ["SOLO"])[0]
                viewer = int(qs.get("seat", ["0"])[0])
                advisor = qs.get("advisor", [app.registry.default_ai])[0]
                room = app.get_room(room_id)
                if room is None:
                    self._send_json({"error": f"房间 {room_id} 不存在"}, status=404)
                    return
                allowed, payload = room.hint_for(viewer, advisor)
                self._send_json(payload, status=200 if allowed else 403)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            data = self._read_json()
            token = self._extract_token(data=data)

            if path == "/api/voice/join":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                ok, code, payload = room.voice_join(
                    peer_id=str(data.get("peer_id", "")),
                    nickname=data.get("nickname"),
                    muted=bool(data.get("muted", False)),
                    token=token,
                )
                self._send_json(payload, status=code)
                return

            if path == "/api/voice/leave":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": True, "peers": []})
                    return
                self._send_json(room.voice_leave(str(data.get("peer_id", ""))))
                return

            if path == "/api/voice/mute":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                self._send_json(room.voice_mute(str(data.get("peer_id", "")), bool(data.get("muted", False))))
                return

            if path == "/api/voice/signal":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                ok, code, payload = room.voice_send_signal(
                    from_id=str(data.get("from", "")),
                    to_id=str(data.get("to", "")),
                    sig_type=str(data.get("type", "")),
                    payload=data.get("payload"),
                )
                self._send_json(payload, status=code)
                return

            if path == "/api/room/create":
                nickname = data.get("nickname")
                room = app.create_friends_room(host_nickname=nickname)
                snap = room.snapshot_for(0, token=room.host_token)
                self._send_json({
                    "room_id": room.room_id,
                    "mode": room.mode,
                    "status": room.status,
                    "seat": 0,
                    "token": room.host_token,
                    "is_host": True,
                    "invite_path": f"/join/{room.room_id}",
                    "snapshot": snap,
                })
                return

            if path == "/api/room/sit":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在或已解散"}, status=404)
                    return
                seat = int(data.get("seat", -1))
                nickname = data.get("nickname")
                ok, code, msg, assigned_token, assigned_seat = room.sit_seat(seat, nickname, token=token)
                use_tok = assigned_token if ok else token
                snap = room.snapshot_for(assigned_seat if ok else -1, token=use_tok)
                self._send_json({
                    "ok": ok,
                    "message": msg,
                    "seat": assigned_seat,
                    "token": assigned_token if ok else None,
                    "is_host": snap["is_host"],
                    "snapshot": snap,
                }, status=code)
                return

            if path == "/api/room/leave":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                ok, code, msg = room.leave_seat(token=token)
                snap = room.snapshot_for(-1, token=token)
                self._send_json({"ok": ok, "message": msg, "snapshot": snap}, status=code)
                return

            if path == "/api/room/exit":
                rid = data.get("room", "")
                room = app.get_room(rid)
                if room is None:
                    self._send_json({"ok": True, "message": "房间已不存在", "dissolved": True}, status=200)
                    return
                ok, code, msg, dissolved = room.exit_room(token=token)
                if ok and dissolved:
                    app.remove_room(rid)
                self._send_json({"ok": ok, "message": msg, "dissolved": dissolved}, status=code)
                return

            if path == "/api/room/kick":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                target_seat = int(data.get("target_seat", -1))
                ok, code, msg = room.kick_seat(target_seat, token=token)
                snap = room.snapshot_for(0, token=token)
                self._send_json({"ok": ok, "message": msg, "snapshot": snap}, status=code)
                return

            if path == "/api/room/start":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                ok, code, msg = room.start_friends_game(token=token)
                snap = room.snapshot_for(0, token=token)
                self._send_json({"ok": ok, "message": msg, "snapshot": snap}, status=code)
                return

            if path == "/api/room/back_to_lobby":
                room = app.get_room(data.get("room", ""))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                ok, code, msg = room.back_to_lobby(token=token)
                snap = room.snapshot_for(0, token=token)
                self._send_json({"ok": ok, "message": msg, "snapshot": snap}, status=code)
                return

            if path == "/api/room/qishou":
                room = app.get_room(data.get("room", "SOLO"))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                if type(data.get("claim")) is not bool:
                    self._send_json({"ok": False, "message": "无效的起手胡选择"}, status=400)
                    return
                seat = int(data.get("seat", -1))
                ok, code, msg = room.submit_qishou_choice(seat, data["claim"], str(data.get("round_id", "")), token=token)
                snap = room.snapshot_for(seat, token=token)
                snap.update(ok=ok, message=msg)
                self._send_json(snap, status=code)
                return

            if path == "/api/room/action":
                room = app.get_room(data.get("room", "SOLO"))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                seat = int(data.get("seat", 0))
                act = int(data["action"])
                ok, code, msg = room.submit_human_action(seat, act, token=token)
                snap = room.snapshot_for(seat, token=token)
                snap["ok"] = ok
                snap["message"] = msg
                self._send_json(snap, status=code)
                return

            if path == "/api/room/new_round":
                room = app.get_room(data.get("room", "SOLO"))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                seat = int(data.get("seat", 0))
                reset_scores = bool(data.get("reset_scores", False))
                ok, code, msg = room.start_new_round(reset_scores=reset_scores, token=token)
                snap = room.snapshot_for(seat, token=token)
                snap["ok"] = ok
                snap["message"] = msg
                self._send_json(snap, status=code)
                return

            if path == "/api/room/config_seat":
                room = app.get_room(data.get("room", "SOLO"))
                if room is None:
                    self._send_json({"ok": False, "message": "房间不存在"}, status=404)
                    return
                target_seat = int(data["target_seat"])
                viewer = int(data.get("seat", 0))
                controller = str(data["controller"])
                name = data.get("name")
                ok, code, msg = room.set_seat(target_seat, controller, name, token=token)
                snap = room.snapshot_for(viewer, token=token)
                snap["ok"] = ok
                snap["message"] = msg
                self._send_json(snap, status=code)
                return

            self._send_json({"error": "Not found"}, status=404)

    return Handler


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_runs = repo_root / "runs"
    default_models = repo_root / "models"
    p = argparse.ArgumentParser(description="Changsha Mahjong Human-vs-AI Web Table")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--runs-dir", type=str, default=str(default_runs))
    p.add_argument("--models-dir", type=str, default=str(default_models), help="Directory containing exported .onnx models")
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "onnx", "torch"], help="Inference backend preference")
    p.add_argument("--auto-download", type=str, default="none", choices=["none", "flagship", "all"], help="Auto-download missing ONNX models from GitHub Release")
    p.add_argument("--gh-mirror", type=str, default=os.environ.get("CSMJ_GH_MIRROR", ""), help="Optional GitHub mirror prefix for auto-download")
    p.add_argument("--replay-file", type=str, default=str(default_runs / "human_replays" / "replays.jsonl"))
    p.add_argument("--cpu", action="store_true", help="Force CPU inference")
    args = p.parse_args()

    models_dir = Path(args.models_dir)
    if args.auto_download != "none":
        import sys
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from download_models import ensure_models, resolve_keys
        try:
            ensure_models(out_dir=models_dir, keys=resolve_keys(args.auto_download), mirror=args.gh_mirror)
        except Exception as exc:
            print(f"[WebServer] Warning: auto-download failed ({exc}); continuing with locally available models.")

    if torch is not None:
        device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    else:
        device = "cpu"
    static_dir = Path(__file__).resolve().parent / "static"
    registry = ModelRegistry(
        device=device,
        runs_dir=Path(args.runs_dir),
        models_dir=models_dir,
        backend=args.backend,
    )
    app = ServerApp(registry=registry, static_dir=static_dir, replay_path=Path(args.replay_file))

    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"[WebServer] Changsha Mahjong Table running at http://localhost:{args.port}/", flush=True)
    print(f"[WebServer] Replays will be saved to: {args.replay_file}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebServer] Shutting down...")


if __name__ == "__main__":
    main()
