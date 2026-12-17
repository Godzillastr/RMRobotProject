"""FZMotion SDK transport, loaded only during collection."""
import asyncio
import logging
from pathlib import Path
import sys
import time
from modules.capture.common.samples import make_sample
LOG = logging.getLogger("capture")

class MocapReceiverMixin:
    async def mocap(self):
        # Lazy imports keep --demo usable without SDK/BLE dependencies.
        import zmq
        import zmq.asyncio
        from modules.capture.mocap.fzmotion import decode_frame, frame_type
        frame_type()  # Fail once, clearly, for a missing/incompatible Protobuf install.

        endpoint = f"tcp://{self.args.mocap_host}:{self.args.sdk_port}"
        self.recorder.metadata["mocap_server"] = {"endpoint": endpoint}
        self.recorder.write_metadata()
        context = zmq.asyncio.Context()
        sequence = 0
        previous_number = None
        try:
            while not self.stop.is_set():
                subscriber = context.socket(zmq.SUB)
                subscriber.setsockopt(zmq.LINGER, 0)
                subscriber.setsockopt(zmq.RCVHWM, 10000)
                subscriber.setsockopt(zmq.SUBSCRIBE, b"")
                try:
                    # Unlike the vendor display demo, do not enable CONFLATE:
                    # every received frame must reach the recorder, not just the latest.
                    subscriber.connect(endpoint)
                    self.states["mocap"] = "等待 SDK 数据"
                    LOG.info("订阅 FZMotion SDK：%s；接收散点、刚体、骨架及灵巧手，无需 ROS", endpoint)
                    deadline = time.perf_counter() + self.args.connect_timeout
                    while not self.stop.is_set():
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            raise TimeoutError("未收到新的有效 SDK 帧；检查传输勾选、开始传输、网卡 IP 和 TCP 6868/防火墙")
                        packet = await asyncio.wait_for(subscriber.recv(), remaining)
                        received = (time.time_ns(), time.perf_counter_ns())
                        self.recorder.packet(packet, received)
                        try:
                            frame = decode_frame(packet)
                        except ValueError as exc:
                            self.protocol_errors += 1
                            self.recorder.save_packet("mocap_unrecognized_frame.bin", packet)
                            if self.protocol_errors == 1 or self.protocol_errors % 100 == 0:
                                LOG.error("SDK 帧无法解析：%s", exc)
                            continue
                        number = frame["frame_number"]
                        if previous_number is not None:
                            delta = (number - previous_number) & 0xFFFFFFFF
                            if delta == 0:
                                self.mocap_duplicate_frames += 1
                                continue
                            if 1 < delta < 0x80000000:
                                self.mocap_frame_gaps += delta - 1
                            elif delta >= 0x80000000:
                                self.mocap_stream_resets += 1
                                LOG.warning("动捕源帧号回退：%s -> %s，作为新时间段记录", previous_number, number)
                        previous_number = number
                        deadline = time.perf_counter() + self.args.data_timeout
                        sequence += 1
                        count = len(frame["markers"])
                        bodies = len(frame["rigid_bodies"])
                        hands = sum(s["type"] == 1 for s in frame["custom_skeletons"])
                        self.states["mocap"] = f"接收中：{count} 散点 / {bodies} 刚体 / {hands} 灵巧手"
                        self.emit(make_sample("mocap", sequence, frame, received))
                except asyncio.CancelledError:
                    raise
                except (TimeoutError, zmq.ZMQError) as exc:
                    LOG.warning("动捕：%s；3 秒后重新订阅", exc or "SDK 数据超时")
                finally:
                    subscriber.close()
                self.states["mocap"] = "重连中"
                await asyncio.sleep(3)
        finally:
            context.term()
