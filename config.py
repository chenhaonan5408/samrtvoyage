"""
需求：管理SmartVoyage项目的配置信息，包括大模型、数据库、日志等配置
思路步骤：
1. 定义项目根目录路径
2. 从本地 .env 文件加载敏感配置（生产/测试/开发/预生产）
3. 创建Config类管理所有配置项
4. 配置大模型参数（API地址、密钥、模型名称）
5. 配置数据库参数（主机、用户名、密码、数据库名）
6. 配置日志文件路径
7. 配置票务查询接口地址
8. 配置意图映射字典
9. 实现根据环境获取不同数据库配置的方法
"""

import os

from dotenv import load_dotenv

# 项目根目录
project_root = os.path.dirname(os.path.abspath(__file__))

# 读取本地 .env（已被 .gitignore 忽略）；不覆盖进程/系统中已有的环境变量
load_dotenv(dotenv_path=os.path.join(project_root, '.env'), override=False)

# 环境：生产/测试/开发/预生产
env = 'test'


class Config:
    """SmartVoyage 的运行配置集合。

    实例属性按用途分为：LLM（``base_url`` / ``api_key`` / ``model_name`` /
    ``temperature``）、MySQL、日志、意图映射、天气与 Milvus/Embedding。这些值
    在构造时从常量或环境变量读取（敏感值可来自根目录的 ``.env``）；调用方通过
    ``Config()`` 获取同一套配置。
    """

    def __init__(self):
        """初始化当前环境的配置值，并把环境变量中的大模型密钥读入实例。"""

        # 大模型配置
        self.base_url = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
        self.api_key = os.getenv('DASHSCOPE_API_KEY')
        self.model_name = 'deepseek-v4.1-flash'

        # 数据库配置
        self.host = os.getenv('MYSQL_HOST', 'localhost')
        self.user = os.getenv('MYSQL_USER', 'root')
        self.password = os.getenv('MYSQL_PASSWORD', '')
        self.database = os.getenv('MYSQL_DATABASE', 'travel_rag')

        # 日志文件路径
        self.log_file = os.path.join(project_root, 'logs', 'app.log')

        # 意图映射
        self.intent = {
            'weather': 'WeatherQueryAssistant',
            'flight': 'TicketAssistant',
            'train': 'TicketAssistant',
            'concert': 'TicketAssistant',
            'order': 'TicketAssistant',
            'car_rental': 'TripAssistant',
            'tour_group': 'TripAssistant',
            'insurance': 'TripAssistant',
            'trip_order': 'TripAssistant',
        }

        # 大模型温度
        self.temperature = 0.1

        # 天气配置
        self.weather_source = 'api'
        self.weather_api_key = os.getenv('WEATHER_API_KEY', '')
        self.weather_base_url = 'https://k544uav444.re.qweatherapi.com/v7/weather/30d'
        self.weather_api_host = 'k544uav444.re.qweatherapi.com'
        self.weather_timezone = 'Asia/Shanghai'

        # 天气城市代码
        self.weather_city_codes = {
            '北京': '101010100',
            '成都': '101270101',
        }

        # 天气定时任务时间
        self.weather_schedule_time = '01:00'

        # Milvus 配置
        self.milvus_host = 'localhost'
        self.milvus_port = 19530
        self.tour_group_collection = 'tour_groups'

        # Embedding 配置
        self.embedding_url = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
        self.embedding_dim = 1024


if __name__ == '__main__':
    print(Config().log_file)
    print(Config().get_mysql_config(env))
