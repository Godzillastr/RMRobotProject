"""GaiaHand20 控制；导入和构造均不连接硬件。"""
from .gaia import GaiaHand, HandError
from .trajectory import TrajectoryPlayer

__all__ = ['GaiaHand', 'HandError', 'TrajectoryPlayer']
