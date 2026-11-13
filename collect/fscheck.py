#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""素材库落盘检查公共模块 —— preannotate.py / autorecord.py 共用。

record.sh 是 bash 脚本，保留等价的 check_storage()（不为 20 行检查引入
Python 依赖）；Python 两处共用本模块，避免 storage.md 记录的「两份副本
必然漂移」的教训（若以后改检查规则，两处都要动）。

挂载本身是环境侧工具（~/bin/nas），本模块只负责**检查**：
  - 软链目标是否存在（NAS 是否挂载）
  - 目标是否落在网络文件系统上（防止未挂载时写进 eMMC）
  - 剩余空间是否够

为什么单独成模块：storage.md 记录过「两份副本必然漂移」的教训，
Python 侧的检查逻辑只留一份（bash 的 record.sh 保留等价实现）。

依赖：仅标准库，兼容 Python 3.6。
"""

from __future__ import print_function

import os

NET_FS = ('fuse', 'nfs', 'cifs', 'smb', '9p')


def mount_fstype(path):
    """返回覆盖 path 的挂载点文件系统类型（/proc/mounts 最长前缀匹配）。"""
    best_len, fstype = -1, ''
    try:
        with open('/proc/mounts') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace('\\040', ' ')
                if path == mp or path.startswith(mp.rstrip('/') + '/'):
                    if len(mp) > best_len:
                        best_len, fstype = len(mp), parts[2]
    except IOError:
        return ''
    return fstype


def check_video_dir(video_dir, allow_local=False):
    """素材库体检。返回 True 可继续，False 应退出（原因已打印）。

    规则与 docs/storage.md 一致：
      - 目录不存在（软链断链）→ 拒绝
      - 普通本地目录（非软链）→ 放行（用户显式选择本地库）
      - 软链目标不在 fuse/nfs/cifs/... 上 → 默认拒绝，--allow-local 放行
    """
    if not os.path.isdir(video_dir):
        print('错误: 素材库目录不可访问: %s' % video_dir)
        if os.path.islink(video_dir):
            print('  %s 是软链 -> %s' % (video_dir, os.readlink(video_dir)))
            print('  目标不存在 = 素材盘未挂载（或挂载已失效）')
        print('  处理: 先挂载素材盘（nas / nas status），再重试；'
              '说明见 docs/storage.md')
        return False

    if not os.path.islink(video_dir):
        return True

    real = os.path.realpath(video_dir)
    fstype = mount_fstype(real)
    if fstype.startswith(NET_FS):
        return True

    if allow_local:
        print('警告: --allow-local 已启用，素材库落在本地盘 %s' % real)
        return True

    print('错误: 素材库落盘位置不在网络挂载上，拒绝运行')
    print('  软链: %s -> %s' % (video_dir, os.readlink(video_dir)))
    print('  实际: %s  (fstype=%s)' % (real, fstype or 'unknown'))
    print('  可能原因: NAS 未挂载，~/nas 只是本地空目录')
    print('  处理: 先 nas 挂载并确认 nas status 正常；确实要用本地盘加 --allow-local')
    return False


def free_gb(path):
    """path 所在文件系统可用空间（GB）；读取失败返回 -1。"""
    try:
        st = os.statvfs(path)
    except OSError:
        return -1.0
    return st.f_bavail * st.f_frsize / (1024.0 ** 3)


def check_free_space(path, min_gb):
    """检查剩余空间。返回 (ok, gb)。"""
    gb = free_gb(path)
    if gb < 0:
        print('错误: 无法读取剩余空间: %s' % path)
        return False, gb
    if gb < min_gb:
        print('错误: %s 所在盘剩余 %.1fGB，低于安全线 %.1fGB'
              % (path, gb, min_gb))
        return False, gb
    return True, gb
