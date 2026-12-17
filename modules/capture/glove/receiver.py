"""Lossless BLE notifications for the capture session."""
import asyncio
import logging
from pathlib import Path
import sys
import time
from modules.capture.common.samples import make_sample
LOG = logging.getLogger("capture")
from modules.capture.glove.protocol import A5Decoder, KEEPALIVE_UUID

class GloveReceiverMixin:
    async def glove(self):
        from bleak import BleakClient, BleakScanner
        sequence = 0
        while not self.stop.is_set():
            self.states["glove"] = "扫描中"
            try:
                if self.args.address:
                    device = await BleakScanner.find_device_by_address(self.args.address, timeout=10)
                else:
                    device = await BleakScanner.find_device_by_filter(
                        lambda d, ad: (ad.local_name or d.name) == self.args.name, timeout=10
                    )
                if device is None:
                    raise ConnectionError(f"未发现手套 {self.args.address or self.args.name}")
                decoder = A5Decoder()
                last_received = time.perf_counter()

                def notify(sender, chunk):
                    nonlocal sequence, last_received
                    received = (time.time_ns(), time.perf_counter_ns())
                    for adc in decoder.feed(chunk):
                        last_received = time.perf_counter()
                        sequence += 1
                        self.emit(make_sample("glove", sequence, {"adc": adc}, received))

                async with BleakClient(device, timeout=20) as client:
                    try:
                        await client.write_gatt_char(KEEPALIVE_UUID, b"\x01", response=False)
                    except Exception as exc:
                        LOG.warning("手套保持连接指令失败，继续尝试订阅：%s", exc)
                    await client.start_notify(self.args.uuid, notify)
                    self.states["glove"] = "已连接"
                    LOG.info("手套已连接：%s", device.name)
                    try:
                        while not self.stop.is_set() and client.is_connected:
                            self.states["glove"] = "已连接" if time.perf_counter() - last_received < 3 else "已连接但无新数据"
                            await asyncio.sleep(0.2)
                    finally:
                        if client.is_connected:
                            try:
                                await client.stop_notify(self.args.uuid)
                            except Exception:
                                pass
                        LOG.info("手套校验失败帧：%d", decoder.bad_checksums)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("手套：%s；3 秒后重试", exc)
            self.states["glove"] = "重连中"
            await asyncio.sleep(3)
