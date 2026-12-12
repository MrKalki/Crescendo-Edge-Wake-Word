from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import queue
import socket
import struct
import threading
import time
import wave
import zlib
from pathlib import Path
from typing import Any

import numpy as np


HEADER = struct.Struct("!4sBBHIIIIIII")
ACK = struct.Struct("!4sBBHII")
MAGIC = b"CRS1"
ACK_MAGIC = b"CRA1"
VERSION = 1
HELLO, ACTIVATE, BEGIN, AUDIO, END = 1, 2, 3, 4, 5


@dataclasses.dataclass
class WakeState:
    uid: int
    device_ms: int
    received_ns: int


@dataclasses.dataclass
class AudioSession:
    uid: int
    sample_rate: int
    begin_device_ms: int
    begin_received_ns: int
    wake: WakeState | None
    expected_sequence: int = 0
    first_audio_received_ns: int | None = None
    audio: bytearray = dataclasses.field(default_factory=bytearray)
    errors: list[str] = dataclasses.field(default_factory=list)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = conn.recv(remaining)
        if not chunk:
            raise ConnectionError("peer closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_ack(conn: socket.socket, frame_type: int, uid: int, status: int = 0) -> None:
    server_ms = (time.monotonic_ns() // 1_000_000) & 0xFFFFFFFF
    conn.sendall(ACK.pack(ACK_MAGIC, frame_type, status, 0, uid, server_ms))


def write_jsonl(path: Path, value: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(value, sort_keys=True)
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def load_model(args: argparse.Namespace):
    if args.no_asr:
        print("REMOTE AUDIO ENDPOINT READY — ASR decoding disabled", flush=True)
        return None, "disabled", "disabled"
    from faster_whisper import WhisperModel

    attempts: list[tuple[str, str]]
    if args.device == "auto":
        attempts = [("cuda", args.compute_type if args.compute_type != "default" else "float16"),
                    ("cpu", "int8")]
    elif args.device == "cuda":
        attempts = [("cuda", args.compute_type if args.compute_type != "default" else "float16")]
    else:
        attempts = [("cpu", args.compute_type if args.compute_type != "default" else "int8")]
    last_error: Exception | None = None
    for device, compute in attempts:
        try:
            print(f"Loading Faster-Whisper {args.model} on {device}/{compute}...", flush=True)
            model = WhisperModel(args.model, device=device, compute_type=compute)
            return model, device, compute
        except Exception as exc:  # CUDA DLL failures fall back to CPU.
            last_error = exc
            print(f"ASR load failed on {device}/{compute}: {exc}", flush=True)
    raise RuntimeError(f"could not load Faster-Whisper: {last_error}")


def decoder_worker(work: queue.Queue, model, args: argparse.Namespace,
                   metrics_path: Path, metrics_lock: threading.Lock,
                   audio_dir: Path | None) -> None:
    while True:
        item = work.get()
        if item is None:
            return
        session, pcm_bytes, record = item
        try:
            if audio_dir is not None:
                wav_path = audio_dir / f"command_uid_{session.uid:04d}.wav"
                with wave.open(str(wav_path), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(session.sample_rate)
                    handle.writeframes(pcm_bytes)
                record["audio_saved"] = str(wav_path)
            else:
                record["audio_saved"] = False

            if model is not None and pcm_bytes:
                audio = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
                started = time.perf_counter_ns()
                segments, info = model.transcribe(
                    audio, language=args.language, beam_size=1,
                    vad_filter=False, condition_on_previous_text=False)
                transcript = " ".join(segment.text.strip() for segment in segments).strip()
                record["transcript"] = transcript
                record["asr_decode_ms"] = round((time.perf_counter_ns() - started) / 1e6, 3)
                record["asr_language"] = info.language
                print(f"TRANSCRIPT [uid={session.uid}]: {transcript or '[no speech]'}", flush=True)
            write_jsonl(metrics_path, record, metrics_lock)
        except Exception as exc:
            record["asr_error"] = str(exc)
            write_jsonl(metrics_path, record, metrics_lock)
            print(f"ASR ERROR [uid={session.uid}]: {exc}", flush=True)
        finally:
            work.task_done()


def handle_client(conn: socket.socket, peer: tuple[str, int], args: argparse.Namespace,
                  work: queue.Queue, metrics_path: Path,
                  metrics_lock: threading.Lock) -> None:
    print(f"ESP32 CONNECTED — {peer[0]}:{peer[1]}", flush=True)
    wake_states: dict[int, WakeState] = {}
    sessions: dict[int, AudioSession] = {}
    while True:
        raw = recv_exact(conn, HEADER.size)
        (magic, frame_type, version, header_size, uid, sequence, device_ms,
         arg0, arg1, payload_size, expected_crc) = HEADER.unpack(raw)
        if magic != MAGIC or version != VERSION or header_size != HEADER.size:
            raise ValueError("invalid CRESCENDO frame header")
        if payload_size > 4096:
            raise ValueError(f"payload too large: {payload_size}")
        payload = recv_exact(conn, payload_size) if payload_size else b""

        if frame_type == HELLO:
            send_ack(conn, HELLO, uid)
            print("CRESCENDO Wi-Fi transport ready", flush=True)
            continue
        if frame_type == ACTIVATE:
            wake_states[uid] = WakeState(uid, device_ms, time.monotonic_ns())
            send_ack(conn, ACTIVATE, uid)
            print(f"WAKE DETECTED [uid={uid}] — ASR READY, speak after the tone", flush=True)
            continue
        if frame_type == BEGIN:
            sessions[uid] = AudioSession(
                uid=uid, sample_rate=arg0, begin_device_ms=device_ms,
                begin_received_ns=time.monotonic_ns(), wake=wake_states.get(uid))
            continue
        if frame_type == AUDIO:
            session = sessions.get(uid)
            if session is None:
                session = AudioSession(uid, 16000, device_ms, time.monotonic_ns(),
                                       wake_states.get(uid))
                session.errors.append("audio_before_begin")
                sessions[uid] = session
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                session.errors.append(
                    f"frame_crc:expected={expected_crc:08x}:actual={actual_crc:08x}")
                continue
            if sequence != session.expected_sequence:
                session.errors.append(
                    f"sequence:expected={session.expected_sequence}:got={sequence}")
                session.expected_sequence = sequence
            session.expected_sequence += 1
            if session.first_audio_received_ns is None:
                session.first_audio_received_ns = time.monotonic_ns()
                delta_ms = None
                if session.wake is not None:
                    delta_ms = round(
                        (session.first_audio_received_ns - session.wake.received_ns) / 1e6, 3)
                print(
                    f"ASR HANDOFF RECEIVED [uid={uid}]"
                    + (f" — wake-session to first audio {delta_ms:.3f} ms" if delta_ms is not None else ""),
                    flush=True)
            session.audio.extend(payload)
            continue
        if frame_type != END:
            raise ValueError(f"unknown frame type {frame_type}")

        session = sessions.pop(uid, None)
        if session is None:
            print(f"STREAM ERROR [uid={uid}]: END without BEGIN", flush=True)
            continue
        actual_total = len(session.audio) // 2
        actual_crc = zlib.crc32(session.audio) & 0xFFFFFFFF
        if actual_total != arg0:
            session.errors.append(f"total_samples:expected={arg0}:got={actual_total}")
        if actual_crc != expected_crc:
            session.errors.append(
                f"whole_crc:expected={expected_crc:08x}:actual={actual_crc:08x}")
        useful_samples = max(0, actual_total - min(arg1, actual_total))
        useful_pcm = bytes(session.audio[: useful_samples * 2])
        first_audio_ms = None
        if session.first_audio_received_ns is not None and session.wake is not None:
            first_audio_ms = round(
                (session.first_audio_received_ns - session.wake.received_ns) / 1e6, 3)
        record = {
            "schema": "crescendo_wifi_asr_session_v1",
            "uid": uid,
            "received_at_utc": utc_now(),
            "transport": "binary_tcp_v1",
            "sample_rate": session.sample_rate,
            "total_samples": actual_total,
            "trim_samples": arg1,
            "useful_samples": useful_samples,
            "duration_ms": round(useful_samples * 1000 / session.sample_rate, 3),
            "wake_session_to_first_audio_ms": first_audio_ms,
            "crc32": f"{actual_crc:08x}",
            "transport_valid": not session.errors,
            "transport_errors": session.errors,
            "audio_retention_default": "memory_only",
        }
        wake_states.pop(uid, None)
        if session.errors:
            print(f"STREAM ERROR [uid={uid}]: {'; '.join(session.errors)}", flush=True)
            record["audio_saved"] = False
            record["asr_skipped"] = "transport_validation_failed"
            write_jsonl(metrics_path, record, metrics_lock)
        else:
            print(f"COMMAND RECEIVED [uid={uid}] — CRC VERIFIED; audio not stored", flush=True)
            work.put((session, useful_pcm, record))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CRESCENDO laptop-hosted remote ASR endpoint")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--language", default="en")
    parser.add_argument("--session-label", default="wifi_live")
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--save-audio", action="store_true",
                        help="Explicit diagnostic option; audio is not saved by default")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = root / "wifi_asr_sessions" / f"{args.session_label}_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=False)
    audio_dir = session_dir / "commands" if args.save_audio else None
    if audio_dir is not None:
        audio_dir.mkdir()
    metrics_path = session_dir / "metrics.jsonl"
    metrics_lock = threading.Lock()
    model, device, compute = load_model(args)
    print(f"CRESCENDO REMOTE ASR READY — {args.model} on {device}/{compute}", flush=True)
    print(f"Listening on {args.bind}:{args.port}; audio retention: "
          f"{'explicitly enabled' if args.save_audio else 'OFF'}", flush=True)

    work: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=decoder_worker,
        args=(work, model, args, metrics_path, metrics_lock, audio_dir),
        daemon=True)
    worker.start()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.bind, args.port))
        server.listen(2)
        try:
            while True:
                conn, peer = server.accept()
                with conn:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    try:
                        handle_client(conn, peer, args, work, metrics_path, metrics_lock)
                    except (ConnectionError, OSError) as exc:
                        print(f"ESP32 DISCONNECTED: {exc}; waiting for reconnection...", flush=True)
                    except Exception as exc:
                        print(f"PROTOCOL ERROR: {exc}; waiting for reconnection...", flush=True)
        except KeyboardInterrupt:
            print("Stopping after pending transcription...", flush=True)
            work.join()
        finally:
            work.put(None)


if __name__ == "__main__":
    main()
