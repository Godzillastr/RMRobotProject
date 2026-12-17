"""Validated A5 BLE frame decoding, without device dependencies."""
import struct
NOTIFY_UUID = "0000fff1-0000-1000-8000-00805f9b34fb"
KEEPALIVE_UUID = "0000fff2-0000-1000-8000-00805f9b34fb"

class A5Decoder:
    """Reassemble all validated 95-byte glove frames across BLE notifications."""

    def __init__(self):
        self.buffer = bytearray()
        self.bad_checksums = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        frames = []
        while self.buffer:
            start = self.buffer.find(b"\xa5\x00\x5f\x03")
            if start < 0:
                # Preserve a possible partial header between notifications.
                del self.buffer[:-3]
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 95:
                break
            frame = self.buffer[:95]
            if sum(frame[:94]) & 0xFF != frame[94]:
                self.bad_checksums += 1
                del self.buffer[0]
                continue
            frames.append(list(struct.unpack(">45H", frame[4:94])))
            del self.buffer[:95]
        return frames
