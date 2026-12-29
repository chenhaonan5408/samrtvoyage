# SmartVoyage Milvus（Standalone）

面向本地开发的 Milvus 2.6.28 单机部署，包含 Milvus、etcd、MinIO 和 Attu 可视化管理工具。配置参考
[Milvus v2.6.28 官方 Docker Compose](https://github.com/milvus-io/milvus/releases/tag/v2.6.28)。

## 启动

在项目根目录执行：

```powershell
docker compose -f docker/milvus/docker-compose.yml up -d
docker compose -f docker/milvus/docker-compose.yml ps
```

首次启动需要拉取镜像，Milvus 健康检查的启动等待时间约 90 秒。

## 连接信息

| 项目 | 值 |
| --- | --- |
| Milvus gRPC / REST | `http://127.0.0.1:19530` |
| 健康检查 | `http://127.0.0.1:9091/healthz` |
| WebUI | `http://127.0.0.1:9091/webui/` |
| Attu 可视化管理 | `http://127.0.0.1:8080` |
| 默认数据库 | `default` |
| 认证 | 未开启（仅监听本机回环地址） |

端口仅绑定 `127.0.0.1`，不要把 19530 直接暴露到公网。当前未开启鉴权。

## Attu 可视化管理

Attu 使用官方 `zilliz/attu:v3.2.0` 镜像，数据保存在命名卷 `smartvoyage-milvus-attu-data`。
已预置连接 `standalone:19530` 的 `default` 数据库，打开 `http://127.0.0.1:8080` 登录即可查看
集合、Schema、索引和数据。

Attu v3.2.0 默认启用本地登录。首次加载时通过 `/login` 页面创建了本机管理员：

- 用户名：`admin`
- 密码：保存在项目目录外的 `%LOCALAPPDATA%\SmartVoyage\attu-admin.credential.txt`（当前 Windows 用户的本地应用数据目录）

该密码是本地 Web 管理密码，不是 Milvus 数据库密码。请不要把密码文件或会话 Cookie 提交到仓库。

查看 Attu 容器状态：

```powershell
docker compose -f docker/milvus/docker-compose.yml ps
docker compose -f docker/milvus/docker-compose.yml logs --tail=50 attu
```

如需重置 Attu 的本机管理员（不会删除 Milvus 数据）：

```powershell
docker compose -f docker/milvus/docker-compose.yml stop attu
docker volume rm smartvoyage-milvus-attu-data
docker compose -f docker/milvus/docker-compose.yml up -d attu
```

重置后再次访问 `/login` 创建新的管理员。

## 数据与维护

- 数据保存在 Docker 命名卷 `smartvoyage-milvus-data`、`smartvoyage-milvus-etcd-data`、
  `smartvoyage-milvus-minio-data`、`smartvoyage-milvus-attu-data` 中，删除容器不会丢数据。
- 查看日志：`docker compose -f docker/milvus/docker-compose.yml logs -f standalone`
- 停止但保留数据：`docker compose -f docker/milvus/docker-compose.yml down`
- 停止并删除全部 Milvus 数据：`docker compose -f docker/milvus/docker-compose.yml down -v`

## Python SDK

Milvus 2.6.x 应搭配 PyMilvus 2.6.x，v2.6.28 发布说明推荐 `pymilvus==2.6.19`。
不要直接安装最新的 3.x 来连接这个 2.6 服务。
