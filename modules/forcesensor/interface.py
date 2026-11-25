"""六维力传感器公共接口：同步读设备，后台采集覆盖最新值。"""
from abc import ABC, abstractmethod
import logging
import math
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)


class ForceSensorError(RuntimeError):
    """设备状态、通信或数据错误，底层异常保留在异常链中。"""


class ForceSensor(ABC):
    """统一传感器接口，生命周期操作由调用方串行执行。

    构造不连接。read/read_async 均返回传感器坐标系六维力副本，
    顺序 Fx/Fy/Fz/Mx/My/Mz，单位 N、N·m，并应用同一软件零偏。
    """

    DEFAULT_FREQUENCY = 245.0  # 采集上限；本机实到约241 Hz，条件见 tests/forcesensor_validation.md。

    def __init__(self, *, timeout=1.0, frequency=DEFAULT_FREQUENCY):
        self.timeout = self._positive(timeout, 'timeout')
        self.frequency = self._positive(frequency, 'frequency')
        self._connected = self._initialized = False
        self._offset = np.zeros(6)
        self._latest = None
        self._error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _positive(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{name} 必须为有限正数')
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} 必须为有限正数')
        return float(value)

    def _require_idle(self):
        if self._thread is not None:
            raise ForceSensorError('后台采集已启动，请先 stop_sampling()')

    def _require_initialized(self):
        if not self._initialized:
            raise ForceSensorError('请先调用 initialize()')

    def _fail(self, exc):
        with self._lock:
            self._latest = None
            self._error = exc
            self._initialized = False

    def connect(self):
        """仅连接设备，已连接时直接返回。"""
        self._require_idle()
        if self._connected:
            return
        try:
            self._connect()
            self._connected = True
        except BaseException as exc:
            self._fail(exc)
            try:
                self._disconnect()
            except Exception:
                logger.exception('连接失败后的资源释放失败')
            if not isinstance(exc, Exception):
                raise
            raise ForceSensorError('传感器连接失败') from exc
        logger.info('力传感器连接成功')

    def initialize(self):
        """配置至可读状态，不置零；失败后的恢复会重新建立连接。"""
        self._require_idle()
        if self._initialized:
            return
        if self._error is not None:
            self.disconnect()
        self.connect()
        try:
            self._initialize()
            self._offset.fill(0)
            self._initialized = True
        except BaseException as exc:
            self._fail(exc)
            try:
                self.disconnect()
            except Exception:
                logger.exception('初始化失败后的资源释放失败')
            if not isinstance(exc, Exception):
                raise
            raise ForceSensorError('传感器初始化失败') from exc
        logger.info('力传感器初始化完成，未执行置零')

    def _read_force(self):
        """公共数值校验；具体实现只负责一次协议读取。"""
        try:
            force = np.asarray(self._read(), dtype=float)
            if force.shape != (6,) or not np.isfinite(force).all():
                raise ValueError('传感器必须返回有限的六维力')
            return force - self._offset
        except BaseException as exc:
            self._fail(exc)
            if not isinstance(exc, Exception):
                raise
            raise ForceSensorError('力传感器读取失败，需重新初始化') from exc

    def read(self) -> np.ndarray:
        """同步读设备，阻塞至完整数据或通信超时；后台采集时不可调用。"""
        self._require_idle()
        self._require_initialized()
        return self._read_force()

    def zero(self, sample_count=0):
        """显式硬件置零；正整数表示额外平均采样并保存软件零偏。"""
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
            raise ValueError('sample_count 必须为非负整数')
        self._require_idle()
        self._require_initialized()
        try:
            self._hardware_zero()
            self._offset.fill(0)
            if sample_count:
                total = np.zeros(6)
                for _ in range(sample_count):
                    total += self._read_force()
                self._offset = total / sample_count
        except BaseException as exc:
            self._fail(exc)
            if not isinstance(exc, Exception):
                raise
            raise ForceSensorError('力传感器置零失败，需重新初始化') from exc
        logger.info('力传感器置零完成，软件零偏采样数=%d', sample_count)

    def start_sampling(self):
        """同步准备首帧，再以构造时指定的 frequency 启动后台更新。"""
        interval = 1.0 / self.frequency
        self._require_idle()
        first = self.read()
        self._stop.clear()
        with self._lock:
            self._latest = first
            self._error = None
        self._thread = threading.Thread(target=self._collect, args=(interval,),
                                        name='force-sensor', daemon=True)
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            with self._lock:
                self._latest = None
            raise
        logger.info('力传感器后台采集启动，上限 %g Hz', self.frequency)

    def _collect(self, interval):
        deadline = time.monotonic()
        try:
            while not self._stop.is_set():
                value = self._read_force()
                with self._lock:
                    if self._stop.is_set():
                        return
                    self._latest = value
                now = time.monotonic()
                # 累计截止时间消除每轮唤醒误差的累积；超期不追赶积压周期。
                deadline = max(deadline + interval, now)
                self._stop.wait(deadline - now)
        except BaseException as exc:
            self._fail(exc)
            if not self._stop.is_set():
                logger.error('力传感器后台采集停止：%s', exc)

    def _check_health_locked(self):
        if self._error is not None:
            raise ForceSensorError('力传感器采集失败，需停止采集并重新初始化') from self._error
        if self._thread is None or self._stop.is_set() or self._latest is None:
            raise ForceSensorError('后台采集未就绪或已停止')

    def read_async(self) -> np.ndarray:
        """立即返回最新值副本，允许重复取值；普通方法，不需要 await。"""
        with self._lock:
            self._check_health_locked()
            return self._latest.copy()

    def check_health(self):
        """只检查后台状态，供运动指令下发前确认已报告的通信错误。"""
        with self._lock:
            self._check_health_locked()

    def stop_sampling(self):
        """等待线程退出并清空缓存；超时保留线程和连接，禁止并发关闭。"""
        thread = self._thread
        if thread is None:
            return
        with self._lock:
            self._stop.set()
            self._latest = None
        thread.join(self.timeout + .5)
        if thread.is_alive():
            raise ForceSensorError('采集线程未退出，不能关闭设备')
        self._thread = None
        logger.info('力传感器后台采集已停止')

    def disconnect(self):
        """先停止采集，再关闭设备；允许重复调用。"""
        self.stop_sampling()
        try:
            self._disconnect()
        except Exception as exc:
            raise ForceSensorError('力传感器关闭失败') from exc
        finally:
            self._connected = self._initialized = False
            self._offset.fill(0)
            with self._lock:
                self._latest = self._error = None

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.disconnect()
        except Exception:
            if exc is None:
                raise
            logger.exception('异常退出时关闭力传感器失败')

    @abstractmethod
    def _connect(self):
        """建立具体设备连接。"""

    @abstractmethod
    def _initialize(self):
        """配置设备至可读状态，不置零。"""

    @abstractmethod
    def _read(self):
        """在通信超时内返回一帧六维物理量，不扣软件零偏。"""

    @abstractmethod
    def _hardware_zero(self):
        """硬件置零，完成后恢复可读状态。"""

    @abstractmethod
    def _disconnect(self):
        """释放具体连接，初始化中途失败时也可调用。"""
