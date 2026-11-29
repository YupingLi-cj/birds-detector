#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""极简 CUDA 显存管理 —— ctypes 直调 CUDA Driver API（libcuda.so）

背景（2026-11-12 TX2 实测）:
  - Ubuntu 18.04 arm64 源里没有 python3-pycuda 包（amd64 有，arm64 未打包）
  - 本机无 pip3，pip 路线需现场编译、依赖链过长
  - TRT 8.2 Python API 只需要整型设备指针 + host↔device 拷贝
  → 用 ctypes 复刻 pycuda.autoinit + mem_alloc/memcpy 的最小等价物（~80 行），
    符合设计原则 §3.2 "不依赖装不上的库"。

实现: cuInit + cuDevicePrimaryCtxRetain + cuCtxSetCurrent（与 pycuda.autoinit 等效），
      内存操作用 cuMemAlloc_v2 / cuMemFree_v2 / cuMemcpyHtoD_v2 / cuMemcpyDtoH_v2。
      注（TX2/L4T R32.7.1 驱动实测踩坑记录，勿改）:
        - ctx 函数: 无后缀版本有效；无 cuDevicePrimaryCtxRetain_v2 / cuDevicePrimaryCtxSetCurrent 符号
        - 内存函数: 无后缀版本是返回 201(invalid context) 的老 ABI 空壳，必须用 _v2
        - primary ctx 与 cuCtxCreate_v2 均可配合 _v2 内存函数工作，取 primary（更贴近 TRT 生态）
"""

from __future__ import print_function

import ctypes

_lib = None        # libcuda.so.1 句柄
_ctx = None        # 已 retain 的 primary context

_CUDA_SUCCESS = 0


def _err_str(rc):
    """CUresult → 可读字符串。"""
    try:
        s = ctypes.c_char_p()
        if _lib.cuGetErrorString(rc, ctypes.byref(s)) == _CUDA_SUCCESS and s.value:
            return s.value.decode('ascii', 'replace')
    except Exception:  # noqa: BLE001
        pass
    return 'CUresult=%d' % rc


def _rebind():
    """把已 retain 的 primary context 绑到当前线程。

    CUDA context 是线程局部的：主线程创建 Detector 后，推理线程直接调
    cuMemcpyHtoD 会报 invalid device context（2026-11-29 TX2 实测）。
    """
    rc = _lib.cuCtxSetCurrent(_ctx)
    if rc != _CUDA_SUCCESS:
        raise RuntimeError('ctx setCurrent 失败: %s' % _err_str(rc))


def _load():
    """惰性加载 libcuda 并初始化 primary context（进程内只做一次）。

    已初始化时只做一次 cuCtxSetCurrent，确保调用线程绑定同一 context。
    """
    global _lib, _ctx
    if _lib is not None:
        _rebind()
        return

    try:
        _lib = ctypes.CDLL('libcuda.so.1')
    except OSError as e:
        raise RuntimeError('加载 libcuda.so.1 失败: %s' % e)

    # --- 函数原型 ---
    _lib.cuInit.argtypes = [ctypes.c_uint]
    _lib.cuInit.restype = ctypes.c_int

    _lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    _lib.cuDeviceGet.restype = ctypes.c_int

    _lib.cuDevicePrimaryCtxRetain.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    _lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int

    _lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
    _lib.cuCtxSetCurrent.restype = ctypes.c_int

    _lib.cuMemAlloc_v2.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    _lib.cuMemAlloc_v2.restype = ctypes.c_int

    _lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    _lib.cuMemFree_v2.restype = ctypes.c_int

    _lib.cuMemcpyHtoD_v2.argtypes = [
        ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    _lib.cuMemcpyHtoD_v2.restype = ctypes.c_int

    _lib.cuMemcpyDtoH_v2.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    _lib.cuMemcpyDtoH_v2.restype = ctypes.c_int

    _lib.cuGetErrorString.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    _lib.cuGetErrorString.restype = ctypes.c_int

    # --- 初始化（等价 pycuda.autoinit）---
    rc = _lib.cuInit(0)
    if rc != _CUDA_SUCCESS:
        raise RuntimeError('cuInit 失败: %s' % _err_str(rc))
    dev = ctypes.c_int()
    rc = _lib.cuDeviceGet(ctypes.byref(dev), 0)
    if rc != _CUDA_SUCCESS:
        raise RuntimeError('cuDeviceGet(0) 失败: %s' % _err_str(rc))
    ctx = ctypes.c_void_p()
    rc = _lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
    if rc != _CUDA_SUCCESS:
        raise RuntimeError('primary ctx retain 失败: %s' % _err_str(rc))
    rc = _lib.cuCtxSetCurrent(ctx)
    if rc != _CUDA_SUCCESS:
        raise RuntimeError('ctx setCurrent 失败: %s' % _err_str(rc))
    _ctx = ctx


class DeviceMemory(object):
    """设备显存块。用法（numpy host buffer ↔ device）:

        dm = DeviceMemory(nbytes)
        dm.copy_from_host(np_array)   # H→D（同步）
        dm.copy_to_host(np_array)     # D→H（同步）
        int(dm)                        # 设备指针（喂给 TRT bindings）
        dm.free()                      # 显式释放（析构时兜底）
    """

    def __init__(self, nbytes):
        _load()
        self.nbytes = int(nbytes)
        if self.nbytes <= 0:
            raise ValueError('nbytes 必须为正: %r' % (nbytes,))
        dptr = ctypes.c_uint64()
        rc = _lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(self.nbytes))
        if rc != _CUDA_SUCCESS:
            raise RuntimeError('cuMemAlloc(%d bytes) 失败: %s'
                               % (self.nbytes, _err_str(rc)))
        self.ptr = int(dptr.value)

    def copy_from_host(self, host_array):
        """host_array: 连续内存的 numpy 数组（调用方保证连续性）。"""
        _load()
        rc = _lib.cuMemcpyHtoD_v2(
            ctypes.c_uint64(self.ptr),
            ctypes.c_void_p(host_array.ctypes.data),
            ctypes.c_size_t(host_array.nbytes))
        if rc != _CUDA_SUCCESS:
            raise RuntimeError('cuMemcpyHtoD 失败: %s' % _err_str(rc))

    def copy_to_host(self, host_array):
        """host_array: 连续内存的 numpy 数组，大小须 ≥ 分配字节数。"""
        _load()
        rc = _lib.cuMemcpyDtoH_v2(
            ctypes.c_void_p(host_array.ctypes.data),
            ctypes.c_uint64(self.ptr),
            ctypes.c_size_t(host_array.nbytes))
        if rc != _CUDA_SUCCESS:
            raise RuntimeError('cuMemcpyDtoH 失败: %s' % _err_str(rc))

    def free(self):
        if getattr(self, 'ptr', 0):
            if _lib is None:
                return
            _load()
            rc = _lib.cuMemFree_v2(ctypes.c_uint64(self.ptr))
            self.ptr = 0
            if rc != _CUDA_SUCCESS:
                raise RuntimeError('cuMemFree 失败: %s' % _err_str(rc))

    def __int__(self):
        return self.ptr

    def __del__(self):
        try:
            self.free()
        except Exception:  # noqa: BLE001  # 解释器退出阶段不再抛错
            pass
