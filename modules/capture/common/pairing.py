"""Original host receipt-time pairing policy."""
from collections import deque
from dataclasses import asdict

class Pairer:
    """For each glove frame, wait a window and choose nearest mocap receipt.

    One mocap frame may serve several glove frames. This is receipt-time
    matching on this PC, not device exposure/acquisition synchronization.
    """

    def __init__(self, max_delta_ms):
        self.window_ns = round(max_delta_ms * 1_000_000)
        self.gloves = deque()
        self.mocap = deque()

    def add(self, sample):
        (self.gloves if sample.source == "glove" else self.mocap).append(sample)

    def ready(self, now_ns, flush=False):
        records = []
        while self.gloves and (flush or now_ns >= self.gloves[0].received_monotonic_ns + self.window_ns):
            glove = self.gloves.popleft()
            target = glove.received_monotonic_ns
            nearest = min(self.mocap, key=lambda s: abs(s.received_monotonic_ns - target), default=None)
            delta = None if nearest is None else nearest.received_monotonic_ns - target
            matched = delta is not None and abs(delta) <= self.window_ns
            records.append({
                "matched": matched,
                "matching_basis": "host_receipt_monotonic_time",
                "delta_ms": delta / 1_000_000 if matched else None,
                "glove": asdict(glove),
                "mocap": asdict(nearest) if matched else None,
            })
        # Retain candidates for the next pending glove, including startup backlog.
        floor = (self.gloves[0].received_monotonic_ns if self.gloves else now_ns) - self.window_ns
        while self.mocap and self.mocap[0].received_monotonic_ns < floor:
            self.mocap.popleft()
        return records
