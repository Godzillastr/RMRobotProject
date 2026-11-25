"""机器人功能包：仅初始化标准日志，导入不调整系统调度或访问硬件。"""
import logging

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(name)s: %(message)s')
