"""
SmartVoyage MySQL 连接池工具

使用 DBUtils.PooledDB + pymysql 管理数据库连接，供天气查询、票务查询/预定等工具复用。

要点：
- 懒加载：第一次真正访问数据库时创建连接池，避免仅导入模块就连接数据库；
- 线程安全：连接池初始化加锁，PooledDB 本身线程安全；
- 归还连接：get_connection() 返回池化连接，使用完必须调用 conn.close()，它会把连接还回池中；
- 失效检测：ping=1，每次借出连接前检查连接是否有效；
- 参数覆盖：可通过环境变量 DB_POOL_MAX_CONNECTIONS、DB_POOL_MIN_CACHED、
  DB_POOL_MAX_CACHED、DB_POOL_MAX_USAGE 调整连接池参数。
"""

import os
import sys
import threading
from typing import Optional

# 保证在项目根目录、utils 目录或作为模块导入时都能找到 config.py
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pymysql
from dbutils.pooled_db import PooledDB

from config import Config

conf = Config()

# 连接池参数（默认：最多 10 个连接，常驻空闲 2 个，最大空闲 5 个，单连接最多复用 1000 次）
DB_POOL_MAX_CONNECTIONS = int(os.getenv('DB_POOL_MAX_CONNECTIONS', '10'))
DB_POOL_MIN_CACHED = int(os.getenv('DB_POOL_MIN_CACHED', '2'))
DB_POOL_MAX_CACHED = int(os.getenv('DB_POOL_MAX_CACHED', '5'))
DB_POOL_MAX_USAGE = int(os.getenv('DB_POOL_MAX_USAGE', '1000'))

_pool: Optional[PooledDB] = None
_pool_lock = threading.Lock()


def _create_pool() -> PooledDB:
    """创建 MySQL 连接池实例"""
    return PooledDB(
        creator=pymysql,
        maxconnections=DB_POOL_MAX_CONNECTIONS,
        mincached=DB_POOL_MIN_CACHED,
        maxcached=DB_POOL_MAX_CACHED,
        blocking=True,
        maxusage=DB_POOL_MAX_USAGE,
        ping=1,
        host=conf.host,
        user=conf.user,
        password=conf.password,
        database=conf.database,
        charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor,
    )


def get_pool() -> PooledDB:
    """获取全局连接池（懒加载，线程安全）"""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = _create_pool()
    return _pool


def get_connection():
    """
    从连接池借出一个数据库连接。

    返回的对象是 pymysql 连接的池化包装；使用完毕后必须调用 conn.close()，
    该操作会把连接归还连接池，而不是真正断开 MySQL 物理连接。
    """
    return get_pool().connection()


def close_pool() -> None:
    """关闭连接池并释放其中所有连接"""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None
