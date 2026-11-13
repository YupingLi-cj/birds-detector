# 素材存储与 NAS 挂载

- 版本：v1.0
- 日期：2026-11-13
- 上游文档：`docs/design.md`（设计方案 v1.0）、`docs/phase0-implementation.md`（阶段 0 实现方案）
- 定位：**A 现在 / C 以后** —— 原始视频库放 NAS；抽帧图与标注集留本地 eMMC；待进入正式批量采集后把 NAS 升级为冷备（§5）
- 仓库边界：本仓库只包含**检查**素材盘是否可用的代码；**挂载**工具 `~/bin/nas` 是环境侧个人运维工具，不入库（§3）

## 1. 事实表

| 项 | 值 |
|---|---|
| 共享 | `//<NAS_IP>/bird`（Samba / SMB，user=<user>，WORKGROUP） |
| 协议栈 | `rclone mount`（用户态 FUSE，无需 root，SMB2/3） |
| 挂载点 | `/home/<user>/nas`（脚本里为 `$HOME/nas`） |
| 容量 | 927G 总量 / 已用 267G / **可用 660G** |
| 项目内接入 | `dataset/raw/videos -> /home/<user>/nas/videos/`（绝对路径软链，已被 `.gitignore` 的 `dataset/` 覆盖，不入库） |
| 挂载脚本 | `~/bin/nas`（个人运维工具，**不在本仓库**；依赖 `rclone` + `~/.config/rclone/rclone.conf` 的 `[nas]` remote） |
| 挂载参数 | `--vfs-cache-mode writes --vfs-cache-max-size 2G --dir-cache-time 10s` |
| 日志 | `~/.cache/rclone/nas.log` |

**为什么素材必须外挂**：TX2 的 eMMC 只有 28GB、可用约 13GB。夜间低细节画面 H.264 实测 1.46 Mbps（约 0.66 GB/小时），但**白天码率高得多**：连续录制 H.264 10.8~12.8 Mbps（约 5.4 GB/小时，2026-11-13 今早 4 段实测），自动事件录制用 MJPG 约 18 Mbps（约 8 GB/小时，P1 实测）。阶段 0 采集 1~2 周零碎时间，本地盘必然写满（`design.md §5.2` 的"磁盘写满"风险项）。

## 2. 目录布局

```
NAS（~/nas）
└── videos/
    ├── day/                # C1a: {period}_%Y%m%d_%H%M%S.mp4（连续录制）
    │                       # C1c: {period}_%Y%m%d_%H%M%S_ev.avi（事件录制）
    ├── night/
    └── .done/              # C1b 幂等标记（段处理完成才写）

仓库（本地 eMMC）
└── dataset/
    ├── raw/videos -> ~/nas/videos        # 软链，NAS 的入口
    └── raw/{day,night}/
        ├── images/          # 抽帧 jpg
        └── labels/          # 同名 YOLO txt
```

抽帧图不放 NAS 的原因：makesense.ai 人工分拣与后续训练要频繁读大量小文件，走 SMB 会明显拖慢操作；且这些是"工作中"数据，不是冷数据。

软链写成**绝对路径**（`/home/<user>/nas/videos`）。换用户名、换机器、或重装后必须重建：

```bash
ln -sfn "$HOME/nas/videos" dataset/raw/videos
```

## 3. 挂载操作

脚本位置：**`~/bin/nas`**。它是个人运维工具，不随本仓库分发（换机器时需自己带上，或按下面命令重建）。子命令：`mount`（默认）/ `umount` / `status`。

```bash
nas            # 挂载（默认命令；幂等，已挂载则跳过）
nas status     # 查看挂载状态 + 容量
nas umount     # 卸载
```

依赖：`rclone`（`~/bin/rclone` 或 PATH 内）、`~/.config/rclone/rclone.conf` 里的 `[nas]` remote、`fusermount3`/`fusermount`。

脚本丢了也不要紧，核心就是这条命令（其余部分只是幂等/状态/错误处理糖）：

```bash
rclone mount nas:bird "$HOME/nas" \
  --vfs-cache-mode writes --vfs-cache-max-size 2G --dir-cache-time 10s \
  --log-file ~/.cache/rclone/nas.log --log-level INFO &
```

> **不要把它拷进本仓库**：项目里只保留一份，即 `~/bin/nas`。两份副本必然会漂移（改了一份另一份还是旧行为），而用软链装回仓库又会让日常命令反向依赖仓库目录。

### 写缓存行为（影响录制安全）

`--vfs-cache-mode writes` 意味着写入先落本地缓存，**文件关闭时才上传**，缓存上限 2GB。实测单个视频段 40~66MB（10 分钟 1080p crf23），远低于上限，因此 ffmpeg `-f segment` 边录边收回尾的 mp4 是安全的。

C1c 的 MJPG 事件文件更大：约 2.2MB/s（18Mbps），程序按 **500MB / 180s** 切分（180s 实际约 400MB），峰值 = 当前文件 400MB + 上传中 400MB ≈ 800MB，留一半余量。单个 1.5GB 的事件文件就会顶满 2GB 缓存，因此不能省掉切分逻辑。

代价：**最后一个未关闭的段可能只在本地缓存里**。断网/断电会丢当前段（不是已关闭的段）。录制结束务必让 ffmpeg 正常收尾（Ctrl-C，不要 `kill -9`）。

## 4. 排障

代码里已内置落盘体检（`record.sh` 的 `check_storage`、`preannotate.py` 的 `check_video_dir`），下面是对应报错的处理。

| 现象 | 原因 | 处理 |
|---|---|---|
| `素材库目录不可访问` / `dataset/raw/videos` 软链目标不存在 | NAS 未挂载，或挂载已失效（dead FUSE） | `nas`；仍失败看 `nas status` 与 `~/.cache/rclone/nas.log` |
| `素材库落盘位置不在网络挂载上`（fstype=ext4/unknown） | `~/nas` 只是本机目录 —— 曾在本机创建过 `videos/`，或压根没挂 | `nas` 挂载后重试；见下方"本地残留目录" |
| `nas status` 报"挂载点存在但连接已失效" | 网络中断留下 dead FUSE | `nas umount`（脚本会 lazy 卸载）后 `nas` |
| 挂载失败 | NAS 未开机/网线/凭据/`rclone.conf` 缺失 | 脚本会打印 rclone 日志尾部；先确认 `ping <NAS_IP>` |
| 容量紧张 | 原始视频长期累积 | `df -h ~/nas`；`nas status` 同看。见 §5 清理口径 |

### 本地残留目录（最容易踩的坑）

NAS 未挂载时，`~/nas` 就是一个普通本地目录。此时 `mkdir dataset/raw/videos/day` 会在 **eMMC** 上真的建出 `~/nas/videos/day`，录像写进去、占满系统盘，而且**挂载后被 NAS 内容遮挡，`ls` 完全看不见**。

检查是否存在残留（先卸载，再看本地目录占用）：

```bash
nas umount
du -sh ~/nas 2>/dev/null      # 非 0 就是残留，需要人工确认后清理
nas
```

`record.sh`/`preannotate.py` 的落盘体检就是为了在起录/跑批前挡住这种情况。确实要写本地盘时加 `--allow-local`（会打印警告）。

## 5. 风险与后续（C 方案）

- **NAS 是原始素材的唯一副本，且无冗余**。927G 单盘，坏了素材就没了；而"鸟在某个姿态下的画面"不可重演，补采只能补到相似样本。这是当前最大的单点风险。
- **冷备触发条件**：进入正式批量采集（日累计 > 20GB，或 Gate 1 前）。做法（届时再定）：NAS 侧 RAID/快照或外接盘离线第二份。原则同 `.gitignore`：数据资产不入 git。
- **不做自动重连重录**：目前断网 = 当前段丢失，不自动补录。如果夜拍无人值守成为常态，再考虑（`design.md §7` 待办）。
- **不删已处理原始视频**：`design.md §4 C1` 明确素材库长期保存，用于将来补难例/换检测器重挖。660G 可用按白天连续录制 5.4GB/h 折算约 120 小时；自动事件录制（MJPG 8GB/h，按鸟在 1/3 时间算约 2.7GB/h）约 240 小时。到 80% 水位再议归档策略。
- **容量水位**：`record.sh` 起录前检查**实际输出目录**所在盘剩余 > 2GB；`autorecord.py` 启动要求 > 10GB、运行中低于 2GB 即停（2026-11-13 修正，原先查的是项目盘）。

## 6. 代码绑定点

| 位置 | 作用 |
|---|---|
| `~/bin/nas`（仓库外） | 挂载/卸载/状态脚本；**唯一副本，改就在这里改** |
| `collect/fscheck.py` | Python 侧落盘检查公共模块：`mount_fstype` / `check_video_dir` / `check_free_space`；`preannotate.py` 与 `autorecord.py` 共用 |
| `collect/record.sh` → `check_storage()` | bash 等价实现：起录前检查软链目标可达 + 落在网络挂载上；`df` 查实际输出目录 |
| `collect/preannotate.py`、`collect/autorecord.py` → `fscheck.check_video_dir()` | 跑批/自动录制前同样的检查（读错目录会产出脏标注） |
| 三者均支持 `--allow-local` | 显式确认写/读本地盘时使用 |
