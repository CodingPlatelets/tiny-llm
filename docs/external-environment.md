# 外置硬盘环境与迁移

2026-10-08 已配置并验证。原学习聊天：[准备 Codex 学习 tiny-llm](codex://threads/01a08754-7619-7521-a39a-5c3c3235d295)。用户和助手消息导出在 `.tiny-llm/original-thread.json`（Git 忽略的本地文件）。项目指令继续使用 `AGENTS.md`、`CLAUDE.md`，最新进度见 `LEARN.md`。

## 使用 macOS GPU 学习

Apple container 运行 Linux，无法直接使用 Metal。Tiny-LLM 的 MLX GPU 运算在 macOS 主机执行；Linux 容器共享同一份源码和模型缓存，用于文件操作与 Linux 工具。容器没有安装 MLX 课程依赖，也没有自动转发 GPU 请求到主机。

在 `/Volumes/base/code/tiny-llm` 下运行：

```sh
scripts/external-run pdm run check-installation
scripts/external-run pdm run test --week 1 --day 5
scripts/external-run pdm run main --solution tiny_llm --loader week1 --model qwen3-0.6b \
  --prompt "Give me a short introduction to large language model"
```

最后一条用于完成 Day 6 后验证生成；当前 `simple_generate` 尚未实现。需要交互式环境时运行 `scripts/external-run`，它会进入配置好外置路径的 shell。为确保缓存路径生效，请使用该入口；直接裸跑其他工具可能使用各自默认的主硬盘缓存。

## Linux 容器

安装来源是 Apple Releases 的 `container-1.5.0-installer-signed.pkg`。使用
`pkgutil --check-signature` 验证签名、比对发布资产 SHA-256 后，用
`pkgutil --expand-full` 提取原始安装内容并复制到外置映像。没有运行 macOS
Installer，也没有向 `/usr/local` 安装程序或登记 pkg 安装收据。

使用原生 `container` CLI；这不是 Docker Engine 的后端替换，不能通过
`docker context` 直接连接。OCI 镜像格式兼容不代表 Docker API 或数据目录兼容。
这次没有安装 Docker。`/Volumes/base/docker` 是用户指定的外置存储目录名，
其中的 sparsebundle 由 Apple container 专用；不要让 Docker Engine 共用内部数据目录。

容器名 `tiny-llm`，ARM64，2 CPU / 2 GiB RAM，基础镜像 `docker.io/library/python:3.12-slim`。创建时的镜像摘要为 `sha256:05cda9777409a9c3ffddd94a4c476b79f0769a0b4857f0c7ed9226b6800b0d6f`。

```sh
container system start
scripts/container-project start
scripts/container-project shell
scripts/container-project python -c 'import platform; print(platform.platform())'
```

容器内项目位于 `/workspace/tiny-llm`，模型缓存位于 `/cache/huggingface`。项目可读写，编辑会同步到主机。项目中的 `.venv` 是 macOS 环境，不能在 Linux 使用。

新机器或删除容器后，用 `scripts/container-project create` 创建；已存在时使用 `start`。镜像、Linux 内核、容器根文件系统和卷的默认存储均在下面的外置映像内。

## VS Code 接入

已安装的 Apple Container Manager 0.9.5 与 Remote - SSH 配合使用。
本项目的 `.appcontainer/devcontainer.json` 配置了 `tiny-llm-vscode`，
共享 `/workspace/tiny-llm` 下的同一份项目，以 SSH 连接，仅向主机
`127.0.0.1:2222` 发布 SSH 端口。VS Code Server、远程扩展和 Linux 工具
安装在容器根文件系统，物理存储也位于 `/Volumes/base/docker` 的映像内。

1. 在本地 VS Code 中打开 `/Volumes/base/code/tiny-llm`。
2. 在本地终端执行 `container system start`，确认命令可用。
3. 按 `Cmd+Shift+P`，运行 **Apple Container: Reopen Folder in Container**。
4. 首次会创建容器、安装 SSH 和基础工具、配置专用 SSH 密钥并打开远程窗口。
5. 左下角显示 `SSH: acm-tiny-llm-vscode` 即为连接成功；远程终端执行
   `uname -s` 应输出 `Linux`。

本机首次验证中，容器内部 SSH 服务正常，但主机的虚拟机 IP 与本地端口
转发连接被重置。因此，已在 `~/.ssh/config` 中为
`acm-tiny-llm-vscode` 单独设置 `ProxyCommand`，调用
`scripts/container-ssh-proxy`。这个脚本用 `container exec -i` 直接承载 SSH
字节流，绕过故障的网络路径。它不会影响其他 SSH 主机，且扩展再次修改
自己的配置块时会保留这个独立设置。“Reopen Folder in Container”仍使用
同一别名；也可直接运行 `Remote-SSH: Connect to Host...` 选择该别名。

如果迁移到新 Mac 或项目路径变更，需要恢复下面的 SSH 配置，并重新使用
Apple Container 扩展配置其专用密钥。`ProxyCommand` 指向新的绝对路径：

```sshconfig
Host acm-tiny-llm-vscode
    ProxyCommand /Volumes/base/code/tiny-llm/scripts/container-ssh-proxy
```

把这个独立配置块放在扩展管理的 `# start-acm-tiny-llm-vscode` 配置块前面。
专用私钥和 SSH 小配置由扩展放在主机 `~/.ssh` 下；Linux 侧 SSH 主机密钥、
VS Code Server 与工具仍存放在外置容器磁盘中。

这里使用 Apple Container 扩展自己的命令；Microsoft 的 Docker Dev Containers
命令并不直接连接 Apple container。配置创建的是带 SSH 的开发容器，
原 `tiny-llm` 容器继续保留。首次连接会安装 Linux 工具和 VS Code Server。

远程 Python 选择 `/usr/local/bin/python`；项目现有 `.venv` 属于 macOS，
不能在 Linux 使用。课程的 MLX/Metal 测试继续在本地窗口中通过
`scripts/external-run` 运行。远程窗口适合 Linux 文件编辑、终端和工具。

如果提示找不到 `container`，在本地 VS Code 集成终端执行
`command -v container`，应找到 `~/.local/bin/container`。重启 VS Code
可刷新扩展宿主的 PATH。不要通过扩展更新工具的 `/usr/local` 安装流程
覆盖本项目的外置安装。

2026-10-08 已完成真实界面验证：远程窗口显示
`tiny-llm [SSH: acm-tiny-llm-vscode]`，文件列表正常加载，集成终端中的
`uname -s`、`pwd`、`python --version` 分别输出 `Linux`、
`/workspace/tiny-llm`、`Python 3.12.15`。VS Code Server 1.141.0 完整安装包
首次下载停滞后，从微软官方 CDN 下载到外置盘并按官方目录布局恢复；
SHA-256 与官方响应摘要相符。已校验安装包保留在外置 `.runtime/cache`。

## 存储位置

| 内容 | 位置 |
|---|---|
| 项目与 Git 历史、课程依赖 | `/Volumes/base/code/tiny-llm`，依赖在 `.venv` |
| 模型缓存 | `/Volumes/base/code/hf` |
| Python 3.12、uv、PDM、工具与缓存 | `/Volumes/base/code/.runtime` |
| container 安装与数据的物理存储 | `/Volumes/base/docker/apple-container.sparsebundle` |
| 映像挂载后的安装目录 | `/Volumes/tiny-llm-container/install/1.5.0` |
| 映像挂载后的数据目录 | `/Volumes/tiny-llm-container/data` |
| 默认 container 入口 | `/Volumes/base/code/.runtime/bin/container` |

`/Volumes/tiny-llm-container` 是挂载视图，实际数据仍在 base 移动硬盘上的 sparsebundle 中。映像容量上限 128 GiB，按实际写入增长，并非预占 128 GiB。原 base 卷仍关闭文件所有权；仅新建的专用映像使用所有权。无需改变原卷权限。系统日志和系统组件仍由 macOS 管理，主硬盘上的既有工具没有删除。

`~/.local/bin/container` 只有一个指向外置入口的符号链接。入口设置 `CONTAINER_APP_ROOT`、`CONTAINER_INSTALL_ROOT`，会在映像未挂载时自动挂载。不要使用安装包附带的 `/usr/local` 更新脚本；升级时需继续遵循外置安装布局。

`scripts/external-run` 还设置了 Hugging Face、uv、PDM、XDG 缓存和临时文件的外置路径。

## 安全拔盘与迁移

先退出使用项目的 shell，停止容器和服务，再卸载映像，最后弹出 base 硬盘：

```sh
container stop tiny-llm
container system stop
hdiutil detach /Volumes/tiny-llm-container
```

不要复制运行中的 sparsebundle。带走整个 `tiny-llm`、`hf`、`.runtime` 目录和 `/Volumes/base/docker` 中的映像。新机器需 Apple Silicon 和 Apple container 支持的 macOS；验证记录不是其他机器的 GPU 可用性保证。

若硬盘仍挂载在 `/Volumes/base`，入口路径不变；在新 Mac 安装命令链接：

```sh
mkdir -p "$HOME/.local/bin"
ln -s /Volumes/base/code/.runtime/bin/container "$HOME/.local/bin/container"
```

将 `$HOME/.local/bin` 放入 PATH。若挂载路径变更，原 `.venv`、工具入口和容器挂载配置含旧绝对路径，需要重建。保留旧 `.venv` 并重新配置外置 macOS 环境：

```sh
mv .venv .venv.previous
scripts/setup-external
```

该脚本保留课程源码，用外置 uv 安装 Python、PDM，并依据现有 `pdm.lock` 重建依赖。随后用 `scripts/external-run pdm run check-installation` 验证 GPU。在新路径重新创建 Linux 容器，让共享目录指向新位置。

## 本次验证

- 官方 Apple container 1.5.0 安装包签名有效，SHA-256 与发布资产摘要相符：`a24808cb202318fa1c3bbee0c6c6887fe1225fe899d7b687a0ddd939bd6573f8`。
- 服务与客户端均为 1.5.0，`system status` 确认安装及数据目录位于专用外置映像。
- macOS CPU / Metal GPU 运算通过；外置 Python 基础解释器已生效。
- 使用外置 PDM 的 Week 1 Day 5：12 passed、4 skipped。跳过项为未缓存的 1.7B / 4B 模型。
- Linux 容器运行成功，源码 SHA-256 与主机一致；双向文件共享和模型缓存读取通过。
- 停止服务并卸载映像后，默认 `container` 命令自动重新挂载外置映像，服务和 `tiny-llm` 容器恢复，项目仍可访问。启动入口明确传入 `--app-root` 和 `--install-root`；仅设置环境变量不足以覆盖 `system start` 的默认值。
- 本地与 origin HEAD 均为 `4bc3ef71bb1c27266b4d1e4a0584d34eba1ee467`（`week1 day5`）。本次没有更改课程实现。
