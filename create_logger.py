"""
需求：为SmartVoyage项目创建和配置日志记录器
思路步骤：
1. 导入必要的模块（logging、os、Config）
2. 定义setup_logger函数配置日志记录器
3. 创建日志文件夹（如果不存在）
4. 获取并配置日志记录器（设置级别、防止重复输出）
5. 定义日志格式
6. 创建控制台处理器（输出INFO级别日志）
7. 创建文件处理器（输出DEBUG级别日志）
8. 将处理器添加到日志记录器中（避免重复添加）
9. 初始化并返回配置好的日志记录器
10. 创建项目的全局日志记录器实例
"""

import logging
import os

from config import Config


def setup_logger(name, log_file='logs/app.log'):
    """按名称获取项目日志器，控制台输出 INFO、文件追加 DEBUG。

    会创建日志文件所在目录，关闭 ``propagate`` 防止根日志器重复打印；同一名称
    的 logger 已带处理器时不再添加，避免重复 import 反复叠加输出。
    """

    # 创建日志文件夹（如果不存在）
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # 获取日志记录器并设置级别
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    # 防止日志向根记录器传播导致重复输出
    logger.propagate = False

    # 定义日志格式
    formatter = logging.Formatter('%(name)s - %(asctime)s - %(levelname)s - %(message)s')

    # 控制台处理器（INFO 级别）
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    # 文件处理器（DEBUG 级别，追加模式，UTF-8）
    file_handler = logging.FileHandler(filename=log_file, encoding='utf-8', mode='a')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    # 避免重复添加处理器
    if not logger.handlers:
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger


logger = setup_logger('SmartVoyage', Config().log_file)
