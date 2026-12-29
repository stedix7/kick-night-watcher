"""Standalone GPU-free Kick live chat spike watcher & lossless (-c copy) clip saver.

Designed for GitHub Actions (up to 6h job limit, 0 cost) or any headless Linux box.
When a chat spike occurs, waits `CLIP_POST_SEC` and concatenates recent rolling
MPEG-TS segments with `ffmpeg -c copy` (zero re-encoding, near-zero CPU).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from curl_cffi import requests as c_req
from curl_cffi.requests import AsyncSession

DEFAULT_WS_URL = "wss://realtime.us-west-2.platform.kick.com/connection/websocket"

REACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("klip", re.compile(r"\b(klip|clip|alın|kaydet|kesin|clipal)\b", re.IGNORECASE)),
    (
        "kahkaha",
        re.compile(
            r"(hahaha+|ahaha+|sjsj+|ajsd+|asdasd+|kekw|omegalul|lulw|koptum|öldüm|gülmekten|lmao|xd+)",
            re.IGNORECASE,
        ),
    ),
    (
        "sok",
        re.compile(
            r"(oha+|yuh+|neee+|wtf|hass+|inanamıyorum|nasıl|şaka|yok artık|monkas|pog|poggers|omg)",
            re.IGNORECASE,
        ),
    ),
    ("sinir", re.compile(r"(rage|kırdı|çıldırdı|patladı|delirdi|sinir|alt\s*f4|masa|klavye)", re.IGNORECASE)),
    ("clutch", re.compile(r"\b(clutch|helal|goat|efso|efsane|mükemmel|krall*|ez|gg|1v[2-5]|ace)\b", re.IGNORECASE)),
)
RANDOM_LAUGH_RE = re.compile(r"(?<!\w)[asdfghjklşizxcvbnm]{7,}(?!\w)", re.IGNORECASE)
GREETING_NOISE_RE = re.compile(r"^(sa|as|slm|selam|merhaba|mrb|hg|hb|iyi yayınlar|güle güle|bye|bb)\s*[!.]*$", re.IGNORECASE)


def classify_reaction(text: str) -> str | None:
    clean = (text or "").strip()
    if not clean or GREETING_NOISE_RE.match(clean):
        return None
    for kind, pattern in REACTION_PATTERNS:
        if pattern.search(clean):
            return kind
    for m in RANDOM_LAUGH_RE.finditer(clean):
        tok = m.group(0).lower()
        if len(set(tok)) >= 4 and sum(ch in "aiı" for ch in tok) <= len(tok) // 4:
            return "kahkaha"
    return None


@dataclass
class _Bucket:
    idx: int
    count: int = 0
    authors: set[str] = field(default_factory=set)
    reactions: Counter[str] = field(default_factory=Counter)


class SimpleSpikeDetector:
    """Chat-only z-score + unique author + reaction spike detector."""

    def __init__(
        self,
        bucket_sec: float = 5.0,
        history_len: int = 36,
        min_messages: int = 8,
        min_unique_authors: int = 4,
        min_z: float = 2.6,
        cooldown_sec: float = 120.0,
    ) -> None:
        self.bucket_sec = bucket_sec
        self.history_len = history_len
        self.min_messages = min_messages
        self.min_unique_authors = min_unique_authors
        self.min_z = min_z
        self.cooldown_sec = cooldown_sec
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[_Bucket]] = {}
        self._messages: dict[str, deque[tuple[float, str, str]]] = {}
        self._last_trigger: dict[str, float] = {}

    def add_chat(self, slug: str, username: str, content: str, ts: float) -> dict[str, Any] | None:
        clean = (content or "").strip()
        if not clean or GREETING_NOISE_RE.match(clean):
            return None
        with self._lock:
            dq = self._buckets.setdefault(slug, deque(maxlen=self.history_len))
            msgs = self._messages.setdefault(slug, deque(maxlen=40))
            idx = int(ts // self.bucket_sec)
            if not dq or idx > dq[-1].idx:
                dq.append(_Bucket(idx=idx))
            b = dq[-1]
            b.count += 1
            b.authors.add(username.lower())
            kind = classify_reaction(clean)
            if kind:
                b.reactions[kind] += 1
            msgs.append((ts, username[:32], clean[:140]))

            if len(dq) < 8:
                return None
            if ts - self._last_trigger.get(slug, 0.0) < self.cooldown_sec:
                return None
            hist = [x.count for x in list(dq)[:-1]]
            mean = sum(hist) / len(hist)
            var = sum((x - mean) ** 2 for x in hist) / len(hist)
            std = max(1.0, var ** 0.5)
            z = (b.count - mean) / std
            unique = len(b.authors)
            if b.count >= self.min_messages and unique >= self.min_unique_authors and z >= self.min_z:
                self._last_trigger[slug] = ts
                top_kind = b.reactions.most_common(1)[0][0] if b.reactions else "klip"
                recent_chat = [f"{u}: {m}" for t, u, m in msgs if ts - t <= 25.0][-15:]
                return {
                    "slug": slug,
                    "peak_ts": ts,
                    "chat_count": b.count,
                    "chat_baseline": round(mean, 2),
                    "chat_z": round(z, 2),
                    "unique_authors": unique,
                    "reaction_kind": top_kind,
                    "trigger_reason": f"sohbet_patlamasi_z{z:.1f}",
                    "chat_messages": recent_chat,
                }
        return None


def fetch_channel_info(slug: str, timeout: float = 12.0) -> dict[str, Any]:
    clean = slug.strip().lower()
    with c_req.Session(impersonate="chrome") as session:
        resp = session.get(f"https://kick.com/api/v2/channels/{clean}", timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Kick API {resp.status_code} ({clean})")
        data = resp.json()
    ls = data.get("livestream")
    is_live = bool(isinstance(ls, dict) and ls.get("is_live", True))
    playback_url = str(data.get("playback_url") or "")
    if is_live and not playback_url:
        try:
            proc = subprocess.run(
                ["yt-dlp", "-g", "--no-warnings", f"https://kick.com/{clean}"],
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode == 0:
                playback_url = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("http")), "")
        except Exception:
            pass
    chatroom = data.get("chatroom") or {}
    return {
        "slug": clean,
        "channel_id": int(data["id"]) if data.get("id") else None,
        "chatroom_id": int(chatroom["id"]) if chatroom.get("id") else None,
        "is_live": is_live,
        "viewer_count": int((ls or {}).get("viewer_count", 0) or 0) if is_live else 0,
        "playback_url": playback_url if is_live else "",
    }


class LosslessBuffer:
    """Rolling FFmpeg MPEG-TS buffer using `-c copy` (near-zero CPU)."""

    def __init__(self, slug: str, root: Path, seg_sec: int = 6, wrap: int = 24) -> None:
        self.slug = slug
        self.seg_dir = root / "buffers" / slug
        self.log_path = root / "logs" / f"buf_{slug}.log"
        self.seg_sec = seg_sec
        self.wrap = wrap
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, playback_url: str) -> None:
        with self._lock:
            if self.is_running:
                return
            self.seg_dir.mkdir(parents=True, exist_ok=True)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            for old in self.seg_dir.glob("seg_*.ts"):
                old.unlink(missing_ok=True)
            self._log_fh = open(self.log_path, "ab")
            pattern = str(self.seg_dir / "seg_%05d.ts")
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning",
                "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5",
                "-i", playback_url,
                "-c", "copy", "-f", "segment",
                "-segment_time", str(self.seg_sec),
                "-segment_wrap", str(self.wrap),
                "-reset_timestamps", "1",
                pattern,
            ]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=self._log_fh)

    def stop(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
            if self._log_fh:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None

    def save_recent_clip(self, out_mp4: Path, window_sec: float) -> bool:
        """Concatenate the newest `window_sec` of .ts segments losslessly."""
        now = time.time()
        segs = sorted(self.seg_dir.glob("seg_*.ts"), key=lambda p: p.stat().st_mtime)
        # Skip the very newest file if ffmpeg might still be flushing it (<1.0s old)
        ready = [p for p in segs if now - p.stat().st_mtime >= 0.8 and p.stat().st_size > 10_000]
        if not ready:
            ready = [p for p in segs if p.stat().st_size > 10_000]
        need = max(2, int(window_sec / self.seg_sec) + 1)
        picked = ready[-need:]
        if len(picked) < 2:
            return False
        list_file = out_mp4.with_suffix(".concat.txt")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with open(list_file, "w", encoding="utf-8") as fh:
            for p in picked:
                safe = str(p.resolve()).replace("'", "'\\''")
                fh.write(f"file '{safe}'\n")
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y", "-v", "error",
                    "-f", "concat", "-safe", "0", "-i", str(list_file),
                    "-c", "copy", "-movflags", "+faststart", str(out_mp4),
                ],
                capture_output=True, text=True, timeout=60,
            )
            return proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 50_000
        finally:
            list_file.unlink(missing_ok=True)


def send_telegram(msg: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": msg}).encode("utf-8")
        urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=10)
    except Exception:
        pass


def _negotiate_ws_url(client_id: str, sample_channel_id: int) -> str:
    with c_req.Session(impersonate="chrome") as sess:
        resp = sess.post(
            f"https://web.kick.com/api/v1/realtime/channels/{sample_channel_id}/chat/connection",
            json={
                "client": {"id": client_id, "type": "web"},
                "capabilities": {"accepted_providers": [{"provider": "centrifugo"}]},
            },
            timeout=12,
        )
        if resp.status_code == 200:
            conns = resp.json().get("data", {}).get("connections", [])
            if conns:
                url = conns[0].get("credentials", {}).get("url")
                if url:
                    return str(url)
    return DEFAULT_WS_URL


def _fetch_guest_token(client_id: str) -> str:
    with c_req.Session(impersonate="chrome") as sess:
        resp = sess.post(
            "https://web.kick.com/api/v1/realtime/auth/connection",
            json={"client_id": client_id},
            timeout=12,
        )
        resp.raise_for_status()
        token = str(resp.json().get("data", {}).get("token") or "")
        if not token:
            raise RuntimeError("Kick Centrifugo misafir tokeni bos dondu")
        return token


def _parse_connect_ttl(raw_frame: str) -> int:
    for line in raw_frame.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" in obj:
            raise RuntimeError(f"Centrifugo hatasi: {obj['error']}")
        if "connect" in obj:
            return max(300, int(obj["connect"].get("ttl", 2400) or 2400))
    return 2400


async def chat_loop(
    targets: dict[int, tuple[str, int | None]],
    detector: SimpleSpikeDetector,
    on_spike: Any,
    stop_at: float,
) -> None:
    msg_total = 0
    last_stat = time.time()
    while time.time() < stop_at:
        if not targets:
            await asyncio.sleep(5)
            continue
        try:
            client_id = str(uuid.uuid4())
            sample_ch = next((v[1] for v in list(targets.values()) if v[1]), None) or 1
            ws_url = await asyncio.to_thread(_negotiate_ws_url, client_id, sample_ch)
            token = await asyncio.to_thread(_fetch_guest_token, client_id)
            async with AsyncSession() as session:
                ws = await session.ws_connect(ws_url, timeout=20)
                try:
                    await ws.send_str(json.dumps({"connect": {"token": token, "name": "js"}, "id": 1}))
                    first_raw = await asyncio.wait_for(ws.recv_str(), timeout=12)
                    ttl = _parse_connect_ttl(first_raw)
                    msg_id = 2
                    subscribed: set[int] = set()
                    token_refresh_at = time.time() + max(60, ttl - 300)

                    async def sync_subs() -> None:
                        nonlocal msg_id
                        desired = set(targets.keys())
                        for cid in list(subscribed - desired):
                            await ws.send_str(json.dumps({"unsubscribe": {"channel": f"chatrooms.{cid}.v2"}, "id": msg_id}))
                            msg_id += 1
                            subscribed.discard(cid)
                        for cid in list(desired - subscribed):
                            await ws.send_str(json.dumps({"subscribe": {"channel": f"chatrooms.{cid}.v2"}, "id": msg_id}))
                            msg_id += 1
                            subscribed.add(cid)

                    await sync_subs()
                    names = ", ".join(v[0] for v in list(targets.values()))
                    print(f"[WS] Baglandi: {names} (ttl={ttl}s)", flush=True)
                    while time.time() < stop_at:
                        if set(targets.keys()) != subscribed:
                            await sync_subs()
                        if time.time() >= token_refresh_at:
                            new_tok = await asyncio.to_thread(_fetch_guest_token, client_id)
                            await ws.send_str(json.dumps({"refresh": {"token": new_tok}, "id": msg_id}))
                            msg_id += 1
                            token_refresh_at = time.time() + max(60, ttl - 300)
                        if time.time() - last_stat >= 300:
                            print(f"[STAT] toplam_mesaj={msg_total} | kanallar={len(subscribed)}", flush=True)
                            last_stat = time.time()
                        try:
                            raw = await asyncio.wait_for(ws.recv_str(), timeout=60)
                        except asyncio.TimeoutError:
                            break
                        for line in raw.splitlines():
                            line = line.strip()
                            if line == "{}":
                                await ws.send_str("{}")
                                continue
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            push = obj.get("push") or {}
                            pub_data = (push.get("pub") or {}).get("data") or {}
                            ev = str(pub_data.get("event") or "")
                            if not (ev.endswith("ChatMessageEvent") or ev.endswith("ChatMessageSentEvent")):
                                continue
                            payload = pub_data.get("data")
                            if isinstance(payload, str):
                                try:
                                    payload = json.loads(payload)
                                except json.JSONDecodeError:
                                    continue
                            if not isinstance(payload, dict):
                                continue
                            ch_name = str(push.get("channel") or "")
                            parts = ch_name.split(".")
                            cid = int(payload.get("chatroom_id") or (parts[1] if len(parts) > 1 and parts[1].isdigit() else 0))
                            meta = targets.get(cid)
                            if not meta:
                                continue
                            slug = meta[0]
                            user = str((payload.get("sender") or {}).get("username") or "").strip()
                            text = str(payload.get("content") or payload.get("message") or "").strip()
                            if not user or not text:
                                continue
                            msg_total += 1
                            spike = detector.add_chat(slug, user, text, time.time())
                            if spike:
                                on_spike(spike)
                finally:
                    await ws.close()
        except Exception as exc:
            print(f"[WS] Hata: {exc}; 10sn sonra tekrar...", flush=True)
            await asyncio.sleep(10)


def main() -> None:
    raw_slugs = os.environ.get("WATCH_STREAMERS", "eray,rraenee,wtcn,hype,jahrein")
    slugs = [s.strip().lower() for s in raw_slugs.split(",") if s.strip()]
    duration_min = max(1, int(os.environ.get("WATCH_DURATION_MIN", "240")))
    max_buf = max(1, int(os.environ.get("MAX_LIVE_BUFFERS", "3")))
    pre_sec = int(os.environ.get("CLIP_PRE_SEC", "40"))
    post_sec = int(os.environ.get("CLIP_POST_SEC", "25"))
    cooldown = float(os.environ.get("COOLDOWN_SEC", "120"))
    max_clips = max(1, int(os.environ.get("MAX_CLIPS", "30")))

    out_root = Path(os.environ.get("OUT_DIR", "out"))
    clips_dir = out_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"

    stop_at = time.time() + duration_min * 60
    print(f"[START] {slugs} | sure={duration_min}dk | max_buf={max_buf} | out={out_root}", flush=True)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg bulunamadi!")

    buffers: dict[str, LosslessBuffer] = {}
    targets: dict[int, tuple[str, int | None]] = {}
    saved_count = 0
    count_lock = threading.Lock()
    manifest_lock = threading.Lock()
    detector = SimpleSpikeDetector(cooldown_sec=cooldown)

    def handle_spike(spike: dict[str, Any]) -> None:
        nonlocal saved_count
        with count_lock:
            if saved_count >= max_clips:
                return
        slug = spike["slug"]
        print(f"[SPIKE] {slug} | {spike['trigger_reason']} | msg={spike['chat_count']}", flush=True)

        def _capture() -> None:
            nonlocal saved_count
            time.sleep(post_sec)
            buf = buffers.get(slug)
            if not buf:
                return
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            out_mp4 = clips_dir / f"{slug}_{stamp}.mp4"
            if buf.save_recent_clip(out_mp4, window_sec=pre_sec + post_sec):
                entry = {**spike, "file": out_mp4.name, "saved_at": stamp}
                with manifest_lock:
                    with open(manifest_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                with count_lock:
                    saved_count += 1
                print(f"[SAVED] {out_mp4.name} ({out_mp4.stat().st_size // 1024} KB)", flush=True)
            else:
                print(f"[SKIP] {slug} yeterli .ts segment yok.", flush=True)

        threading.Thread(target=_capture, daemon=True).start()

    def poller() -> None:
        while time.time() < stop_at:
            live: list[dict[str, Any]] = []
            for slug in slugs:
                try:
                    info = fetch_channel_info(slug)
                    if info["is_live"] and info["playback_url"] and info["chatroom_id"]:
                        live.append(info)
                except Exception as exc:
                    print(f"[POLL] {slug}: {exc}", flush=True)
            live.sort(key=lambda x: x["viewer_count"], reverse=True)
            picked = live[:max_buf]
            active_slugs = {x["slug"] for x in picked}
            new_targets: dict[int, tuple[str, int | None]] = {}
            for info in picked:
                s = info["slug"]
                new_targets[info["chatroom_id"]] = (s, info.get("channel_id"))
                buf = buffers.setdefault(s, LosslessBuffer(s, out_root))
                if not buf.is_running:
                    buf.start(info["playback_url"])
                    print(f"[BUF+] {s} baslatildi ({info['viewer_count']} izleyici)", flush=True)
            targets.clear()
            targets.update(new_targets)
            for s, buf in list(buffers.items()):
                if s not in active_slugs and buf.is_running:
                    buf.stop()
                    print(f"[BUF-] {s} durduruldu (yayin kapandi)", flush=True)
            time.sleep(60)

    threading.Thread(target=poller, daemon=True).start()
    try:
        asyncio.run(chat_loop(targets, detector, handle_spike, stop_at))
    finally:
        for buf in buffers.values():
            buf.stop()
        summary = f"Gece Nobetcisi bitti: {saved_count} ham klip kaydedildi ({duration_min} dk)."
        print(f"[DONE] {summary}", flush=True)
        send_telegram(summary)


if __name__ == "__main__":
    main()
