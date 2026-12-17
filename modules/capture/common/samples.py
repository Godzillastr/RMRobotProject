"""Capture samples with unchanged source and receipt timestamps."""
from dataclasses import dataclass
import time

@dataclass
class Sample:
    source: str
    sequence: int
    received_unix_ns: int
    received_monotonic_ns: int
    data: dict

def make_sample(source, sequence, data, received=None):
    if received is None:
        received = (time.time_ns(), time.perf_counter_ns())
    return Sample(source, sequence, received[0], received[1], data)
