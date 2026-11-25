"""奥比 RGBD 相机：后台采集，前台读取最新图像缓存。"""
import logging
import math
import sys
import tempfile
import threading
import time
from numbers import Real
from pathlib import Path

import cv2
import numpy as np
from vendor.orbbec import Config, OBFormat, OBSensorType, Pipeline, sdk


logger = logging.getLogger(__name__)


class OrbbecCamera:
    """后台按 fps 限速采集默认设备，read() 返回最新缓存的独立副本。

    构造时不连接设备；使用 start()/stop() 或 with 管理生命周期。
    fps 是软件采集频率上限，不修改设备流帧率。不做空间对齐或曝光同步。
    """

    def __init__(self, fps: float = 30):
        if isinstance(fps, bool) or not isinstance(fps, Real) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('fps 必须是有限正数')
        self._interval = 1.0 / fps
        self._pipeline = None
        self._thread = None
        self._stop_event = threading.Event()
        self._condition = threading.Condition()
        self._lifecycle_lock = threading.Lock()
        self._latest = None
        self._error = None
        self._intrinsics = None
        self._distortion = None
        self._extrinsics = None

    def start(self) -> 'OrbbecCamera':
        """打开 BGRA 彩色流、默认深度流并启动采集线程；已运行时直接返回。"""
        with self._lifecycle_lock:
            if self._pipeline is not None:
                if self._stop_event.is_set():
                    raise RuntimeError('采集已中断，请先 stop() 再 start()') from self._error
                logger.debug('相机已运行，复用当前采集线程')
                return self
            logger.info('正在启动相机，后台采集频率上限：%g fps', 1 / self._interval)
            pipeline = None
            try:
                log_dir = Path(__file__).resolve().parents[2] / 'Log'
                if sys.platform == 'win32':
                    # SDK v1 的 Windows 文件日志不支持 UTF-8 中文项目路径。
                    log_dir = Path(tempfile.gettempdir()) / 'FRRobotProject' / 'OrbbecSDK'
                log_dir.mkdir(parents=True, exist_ok=True)
                sdk.Context.set_logger_to_file(sdk.OBLogLevel.WARNING, str(log_dir))
                sdk.Context.set_logger_to_console(sdk.OBLogLevel.FATAL)
                pipeline = Pipeline()
                config = Config()
                intrinsics = {}
                distortion = {}
                for sensor in (OBSensorType.COLOR_SENSOR, OBSensorType.DEPTH_SENSOR):
                    profiles = pipeline.get_stream_profile_list(sensor)
                    profile = profiles.get_default_video_stream_profile()
                    if sensor == OBSensorType.COLOR_SENSOR:
                        # SDK 完成解码和格式转换，Python 直接接收 OpenCV 支持的 BGRA。
                        profile = profiles.get_video_stream_profile(
                            profile.get_width(), profile.get_height(),
                            OBFormat.BGRA, profile.get_fps())
                    config.enable_stream(profile)
                    # 缓存同一实际选用流的内参和畸变，不持有 SDK 参数对象。
                    intr = profile.get_intrinsic()
                    stream = 'color' if sensor == OBSensorType.COLOR_SENSOR else 'depth'
                    values = {
                        'width': int(intr.width), 'height': int(intr.height),
                        'fx': float(intr.fx), 'fy': float(intr.fy),
                        'cx': float(intr.cx), 'cy': float(intr.cy),
                    }
                    if (values['width'] <= 0 or values['height'] <= 0
                            or not all(math.isfinite(values[k]) for k in ('fx', 'fy', 'cx', 'cy'))
                            or values['fx'] <= 0 or values['fy'] <= 0):
                        raise ValueError(f'{stream} 流返回无效内参：{values}')
                    intrinsics[stream] = values
                    dist = profile.get_distortion()
                    coefficients = {
                        key: float(getattr(dist, key))
                        for key in ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')
                    }
                    if not all(math.isfinite(value) for value in coefficients.values()):
                        raise ValueError(f'{stream} 流返回无效畸变系数：{coefficients}')
                    distortion[stream] = coefficients
                pipeline.start(config)
                # SDK v1.3.4: rot 是行优先 3×3，transform 是深度到彩色平移（mm）。
                transform = pipeline.get_camera_param().transform
                rotation = np.asarray(transform.rot, dtype=np.float64)
                translation = np.asarray(transform.transform, dtype=np.float64)
                if (rotation.shape != (3, 3) or translation.shape != (3,)
                        or not np.isfinite(rotation).all() or not np.isfinite(translation).all()):
                    raise ValueError('深度到彩色外参形状无效或包含非有限值')
                if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
                        or not np.isclose(np.linalg.det(rotation), 1., atol=1e-4, rtol=0)):
                    raise ValueError('深度到彩色外参旋转必须为正交且行列式为 +1 的矩阵')
                # 只在验证后消除原生 float 精度误差，输出严格 SO(3)。
                u, _, vh = np.linalg.svd(rotation)
                extrinsics = np.eye(4, dtype=np.float64)
                extrinsics[:3, :3] = u @ vh
                extrinsics[:3, 3] = translation / 1000.
                with self._condition:
                    self._latest = self._error = None
                    self._stop_event.clear()
                    self._intrinsics = intrinsics
                    self._distortion = distortion
                    self._extrinsics = extrinsics
                    self._pipeline = pipeline
                self._thread = threading.Thread(
                    target=self._capture_loop, name='OrbbecCapture', daemon=True)
                self._thread.start()
                logger.info('相机内参已缓存：%s', intrinsics)
                logger.info('相机畸变系数已缓存：%s', distortion)
                logger.info('相机采集线程已启动')
            except Exception:
                logger.exception('相机启动失败')
                with self._condition:
                    self._stop_event.set()
                    self._pipeline = None
                    self._intrinsics = None
                    self._distortion = None
                    self._extrinsics = None
                    self._thread = None
                    self._condition.notify_all()
                if pipeline is not None:
                    try:
                        pipeline.stop()
                    except Exception:
                        logger.exception('相机启动失败后，设备清理失败')
                raise
        return self

    def get_intrinsics(self, stream: str = 'color') -> dict[str, int | float]:
        """返回 start() 缓存的流内参副本，不再次访问 SDK。

        stream 为 'color' 或 'depth'；返回 width、height、fx、fy、cx、cy。
        内参对应原始流分辨率；图像缩放或裁剪后需相应调整。
        必须先成功 start()；stop() 清空缓存，再次启动会重新读取。
        """
        if stream not in ('color', 'depth'):
            raise ValueError("stream 必须为 'color' 或 'depth'")
        with self._condition:
            if self._intrinsics is None:
                raise RuntimeError('相机内参尚未初始化，请先成功调用 start()')
            return self._intrinsics[stream].copy()

    def get_distortion(self, stream: str = 'color') -> dict[str, float]:
        """返回 start() 从实际流 profile 读取的畸变系数副本。

        stream 为 'color' 或 'depth'，字段为 k1、k2、p1、p2、k3、k4、k5、k6。
        必须先成功 start()；stop() 清空缓存，下次启动重新读取。
        重复调用不访问 SDK；不做去畸变，也不把读取失败替换为零系数。
        SDK 返回全零时原样保留，不能据此判断图像是否已经去畸变。
        """
        if stream not in ('color', 'depth'):
            raise ValueError("stream 必须为 'color' 或 'depth'")
        with self._condition:
            if self._distortion is None:
                raise RuntimeError('相机畸变系数尚未初始化，请先成功调用 start()')
            return self._distortion[stream].copy()

    def get_extrinsics(self) -> np.ndarray:
        """返回缓存的 T_color_depth 独立副本，float64 4×4，平移单位为米。

        满足 p_color = R @ p_depth + t，输入/输出三维坐标均为米。
        start() 从 SDK 获取并校验外参，修正旋转的原生浮点舍入误差；
        不做图像对齐。必须先成功 start()；成功 stop() 后清空缓存。
        重复读取不访问 SDK；后台采集故障不会自动删除参数。
        """
        with self._condition:
            if self._extrinsics is None:
                raise RuntimeError('相机外参尚未初始化，请先成功调用 start()')
            return self._extrinsics.copy()

    def read(self, timeout_ms: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        """返回最新缓存 (BGRA uint8 四通道, 毫米深度 float32)，不调用设备采集接口。

        有缓存立即返回；无缓存最多等待 timeout_ms。0 表示不等待。
        允许重复读取同一帧；设备不出新帧时缓存保持不变。
        后台异常抛 RuntimeError（原异常保存在 __cause__），不会返回旧缓存。
        """
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 0:
            raise ValueError('timeout_ms 必须为非负整数')
        deadline = time.monotonic() + timeout_ms / 1000
        with self._condition:
            while True:
                if self._error is not None:
                    raise RuntimeError('相机后台采集失败') from self._error
                if self._pipeline is None or self._stop_event.is_set():
                    raise RuntimeError('相机尚未启动或已停止')
                if self._latest is not None:
                    color, depth = self._latest
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.debug('等待图像缓存超时：%d ms', timeout_ms)
                    raise TimeoutError(f'在 {timeout_ms} ms 内未收到完整图像缓存')
                self._condition.wait(remaining)
        # 缓存仅整体替换，锁外复制不会阻塞采集；调用者可自由修改副本。
        return color.copy(), depth.copy()

    def _capture_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                started = time.monotonic()
                frames = self._pipeline.wait_for_frames(200)
                images = _decode_frames(frames)
                if images is not None:
                    with self._condition:
                        if not self._stop_event.is_set():
                            if self._latest is None:
                                logger.info('首帧已到达：彩色 %s，深度 %s',
                                            images[0].shape, images[1].shape)
                            self._latest = images
                            self._condition.notify_all()
                self._stop_event.wait(max(0, self._interval - (time.monotonic() - started)))
        except Exception as exc:
            logger.exception('相机后台采集失败，采集线程将退出')
            with self._condition:
                self._error = exc
                self._stop_event.set()
                self._condition.notify_all()

    def stop(self) -> None:
        """先停止线程，再释放设备并清空缓存；可重复调用。"""
        with self._lifecycle_lock:
            with self._condition:
                self._stop_event.set()
                self._condition.notify_all()
            if self._thread is not None:
                self._thread.join(timeout=2)
                if self._thread.is_alive():
                    logger.error('采集线程未在 2 秒内退出，设备暂不释放')
                    raise RuntimeError('采集线程未退出，设备尚未释放，可再次调用 stop()')
            if self._pipeline is not None:
                try:
                    self._pipeline.stop()
                except Exception:
                    logger.exception('相机停止失败，保留设备引用供重试')
                    raise
                logger.info('相机采集已停止，设备已释放')
            with self._condition:
                self._pipeline = self._thread = None
                self._intrinsics = None
                self._distortion = None
                self._extrinsics = None
                self._latest = self._error = None

    def __enter__(self) -> 'OrbbecCamera':
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()


def _decode_frames(frames):
    if frames is None:
        return None
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if color is None or depth is None:
        return None
    color_image = _to_opencv(color)
    if depth.get_format() != OBFormat.Y16:
        raise ValueError(f'不支持的深度格式：{depth.get_format()}')
    depth_mm = np.frombuffer(
        np.ascontiguousarray(depth.get_data()), dtype='<u2'
    ).reshape(depth.get_height(), depth.get_width()).astype(np.float32)
    scale = depth.get_depth_scale()
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f'无效的深度比例：{scale}')
    depth_mm *= scale
    return color_image, depth_mm


def _to_opencv(frame) -> np.ndarray:
    """BGRA/BGR 直接取数组；其他格式保留转换路径，返回 OpenCV 图像。"""
    width, height = frame.get_width(), frame.get_height()
    fmt = frame.get_format()
    data = np.frombuffer(np.ascontiguousarray(frame.get_data()), dtype=np.uint8)
    if fmt == OBFormat.BGRA:
        # 不做颜色转换；复制以保证 SDK 帧释放后缓存仍有效。
        return data.reshape(height, width, 4).copy()
    if fmt == OBFormat.MJPG:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None or image.shape != (height, width, 3):
            raise ValueError('MJPG 彩色帧损坏或尺寸不匹配')
        return image
    if fmt == OBFormat.BGR:
        return data.reshape(height, width, 3).copy()
    if fmt == OBFormat.RGB:
        return cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    packed_yuv = {
        OBFormat.YUYV: cv2.COLOR_YUV2BGR_YUYV,
        OBFormat.UYVY: cv2.COLOR_YUV2BGR_UYVY,
    }
    if fmt in packed_yuv:
        return cv2.cvtColor(data.reshape(height, width, 2), packed_yuv[fmt])
    planar_yuv = {
        OBFormat.I420: cv2.COLOR_YUV2BGR_I420,
        OBFormat.NV12: cv2.COLOR_YUV2BGR_NV12,
        OBFormat.NV21: cv2.COLOR_YUV2BGR_NV21,
    }
    if fmt in planar_yuv:
        return cv2.cvtColor(data.reshape(height * 3 // 2, width), planar_yuv[fmt])
    raise ValueError(f'不支持的彩色格式：{fmt}')
