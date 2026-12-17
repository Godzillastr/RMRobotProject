"""Append-only capture session persistence."""
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import struct
from pathlib import Path
from modules.capture.mocap.assets import asset_flags
LOG = logging.getLogger("capture")

class Recorder:
    def __init__(self, directory, args):
        directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.files = {}
        try:
            for name in ("glove_raw", "mocap_raw", "paired"):
                self.files[name] = (directory / f"{name}.jsonl").open("x", encoding="utf-8")
            self.files["csv"] = (directory / "paired.csv").open("x", encoding="utf-8-sig", newline="")
            self.files["packets"] = (directory / "mocap_packets.bin").open("xb")
        except BaseException:
            self.close()
            raise
        self.csv = csv.writer(self.files["csv"])
        self.csv.writerow([
            "mode", "matched", "glove_sequence", "glove_received_unix_ns",
            "mocap_frame_number", "mocap_received_unix_ns", "delta_ms",
            "coordinate_unit", "up_axis", "marker_id", "x", "y", "z",
            *[f"adc_{i:02d}" for i in range(1, 46)],
            "marker_name", "mocap_source_timestamp", "mocap_camera_sync_timestamp",
            "mocap_broadcast_timestamp",
        ])
        self.mode = "demo" if args.demo else "live"
        self.unit = args.coordinate_unit
        self.up_axis = args.up_axis
        self.skeleton_space = getattr(args, "skeleton_space", "unknown")
        if args.demo and self.skeleton_space == "unknown":
            self.skeleton_space = "world"  # The synthetic generator defines this mode.
        self.counts = {"glove": 0, "mocap": 0, "paired": 0, "unmatched": 0,
                       "mocap_with_markers": 0, "paired_with_markers": 0}
        for source in ("mocap", "paired"):
            for kind in ("assets", "rigid_bodies", "hands", "skeletons", "marker_sets"):
                self.counts[f"{source}_with_{kind}"] = 0
        self.counts["sdk_packets"] = 0
        self.metadata = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "mode": self.mode,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "timestamp_meaning": "Host receipt/complete-frame time, not hardware acquisition time",
            "matching_clock": "time.perf_counter_ns (high-resolution monotonic clock)",
            "delta_sign": "mocap receipt minus glove receipt",
            "mocap_frame_reuse": True,
            "coordinate_unit": self.unit,
            "up_axis": self.up_axis,
            "format_version": 2,
            "skeleton_space": self.skeleton_space,
            "angle_unit": "unknown; SDK angle values are stored unchanged",
            "quaternion_order": "qx, qy, qz, qw",
            "raw_packet_format": "mocap_packets.bin: repeated little-endian <QQI (receipt Unix ns, receipt monotonic ns, payload byte length), then exact SDK payload; includes invalid and duplicate packets",
            "csv_scope": "paired.csv contains scatter markers and ADC; all assets are in mocap_raw.jsonl and paired.jsonl",
            "capture_mode": "video_tactile" if getattr(args, "video_tactile", False) else
                            "glove_only" if getattr(args, "glove_only", False) else
                            "mocap_only" if args.mocap_only else "combined",
            "protocol": "demo" if args.demo else "BLE A5" if getattr(args, "glove_only", False) else "LuMoSDK ZeroMQ SUB / Protobuf",
            "protocol_reference": "modules/capture/glove/protocol.py" if getattr(args, "glove_only", False) else "vendor/hdx/fzmotion/schema_source.json",
            "source_timestamp_unit": "unknown; all source clock values are stored unchanged",
            "mocap_frame_gap_meaning": "Missing source frame numbers, which can also result from configured broadcast rate",
        }
        self.write_metadata()

    def write_metadata(self):
        (self.directory / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )

    def raw(self, sample):
        self.files[f"{sample.source}_raw"].write(json.dumps(asdict(sample), allow_nan=False) + "\n")
        self.counts[sample.source] += 1
        if sample.source == "mocap":
            self._count_assets("mocap", sample.data)

    def _count_assets(self, source, data):
        for kind, present in asset_flags(data).items():
            self.counts[f"{source}_with_{kind}"] += int(present)

    def packet(self, packet, received):
        """Keep every received SDK payload, before decode or duplicate filtering."""
        self.files["packets"].write(struct.pack("<QQI", *received, len(packet)) + packet)
        self.counts["sdk_packets"] += 1

    def pair(self, record):
        record["mode"] = self.mode
        record["coordinate_unit"] = self.unit
        record["up_axis"] = self.up_axis
        self.files["paired"].write(json.dumps(record, allow_nan=False) + "\n")
        self.counts["paired"] += 1
        self.counts["unmatched"] += not record["matched"]
        glove = record["glove"]
        mocap = record["mocap"]
        # A blank marker row preserves unmatched and zero-marker frames.
        markers = mocap["data"]["markers"] if mocap else []
        self._count_assets("paired", mocap["data"] if mocap else {})
        for marker in markers or [None]:
            self.csv.writerow([
                self.mode, int(record["matched"]), glove["sequence"], glove["received_unix_ns"],
                mocap["data"]["frame_number"] if mocap else "",
                mocap["received_unix_ns"] if mocap else "",
                record["delta_ms"] if record["delta_ms"] is not None else "",
                self.unit, self.up_axis,
                *[marker[key] if marker is not None else "" for key in ("id", "x", "y", "z")],
                *glove["data"]["adc"],
                marker.get("name", "") if marker is not None else "",
                *[mocap["data"].get(key) if mocap else None for key in
                  ("source_timestamp", "camera_sync_timestamp", "broadcast_timestamp")],
            ])

    def flush(self):
        for stream in self.files.values():
            stream.flush()

    def save_packet(self, name, packet):
        path = self.directory / name
        if not path.exists():
            path.write_bytes(packet)
            LOG.error("已保留首个不兼容数据包：%s", path)

    def close(self):
        for stream in self.files.values():
            stream.close()
