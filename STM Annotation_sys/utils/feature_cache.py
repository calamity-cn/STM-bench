# utils/feature_cache.py
"""训练特征缓存。

训练集是"已标注图片 + 其特征向量"。特征提取要读图、算梯度/直方图/纹理，
几千张图要好几分钟；但只要图片和 JSON 没变，同一张图的特征每次都是同一个
值，重复计算纯属浪费。这里把特征按「图片文件名」缓存到 npz，用
「图片 mtime + JSON mtime」做版本戳：

    stamp 变了（图片或参数 JSON 被替换）→ 重新提取
    stamp 没变                          → 直接用缓存

重标不影响缓存（标签不参与特征），几十倍地缩短重复训练前的等待时间。
"""
import os

import numpy as np


class FeatureCache:
    """极简磁盘缓存：name -> (stamp, feature_vector)。"""

    #: 缓存格式版本（字段结构变化时 +1，旧文件自动作废）
    VERSION = 1

    def __init__(self, path: str, schema_version: int):
        self.path = path
        self.schema_version = int(schema_version)
        self._entries = {}          # name -> (stamp: float, feature: np.ndarray)
        self._dirty = False
        self.load_error = None
        self._load()

    # ------------------------------------------------------------------
    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with np.load(self.path, allow_pickle=False) as data:
                if int(data['version'][0]) != self.VERSION:
                    return
                if int(data['schema'][0]) != self.schema_version:
                    # 特征集版本变了（例如新增/删除了特征），整份缓存作废
                    print('[特征缓存] 特征 schema 已变化，缓存作废并重新提取')
                    return
                names = data['names']
                stamps = data['stamps']
                features = data['features']
                for index, name in enumerate(names):
                    self._entries[str(name)] = (float(stamps[index]), features[index])
        except Exception as error:            # 缓存损坏不应阻断训练
            self.load_error = error
            self._entries = {}
            print(f'[特征缓存] 读取失败，将重新提取: {error}')

    # ------------------------------------------------------------------
    def get(self, name: str, stamp: float):
        """命中且版本戳一致时返回特征，否则返回 None。"""
        entry = self._entries.get(name)
        if entry is None or stamp is None:
            return None
        cached_stamp, feature = entry
        if abs(cached_stamp - stamp) > 1e-6:
            return None
        return feature

    def put(self, name: str, stamp: float, feature) -> None:
        if stamp is None or feature is None:
            return
        self._entries[name] = (
            float(stamp), np.asarray(feature, dtype=np.float32)
        )
        self._dirty = True

    def save(self) -> bool:
        """写回磁盘（先写临时文件再原子替换，避免中断留下半个文件）。"""
        if not self._dirty or not self._entries:
            return False
        names = sorted(self._entries)
        stamps = np.asarray(
            [self._entries[n][0] for n in names], dtype=np.float64
        )
        features = np.stack([self._entries[n][1] for n in names]).astype(np.float32)

        try:
            os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
            tmp = self.path + '.tmp'
            with open(tmp, 'wb') as handle:
                np.savez_compressed(
                    handle,
                    version=np.asarray([self.VERSION]),
                    schema=np.asarray([self.schema_version]),
                    names=np.asarray(names),
                    stamps=stamps,
                    features=features,
                )
            os.replace(tmp, self.path)
            self._dirty = False
            return True
        except Exception as error:
            print(f'[特征缓存] 写入失败（不影响本次训练）: {error}')
            return False

    def __len__(self):
        return len(self._entries)
