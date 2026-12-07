#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载完核对（7.7）：逐个文件和 ModelScope 上的大小比；最后打印 model_type，确认 transformers 认得它。
用法：python data/check_download.py <ModelScope 名> <本地目录>"""
import os, sys
from modelscope.hub.api import HubApi
from transformers import AutoConfig

rid, M = sys.argv[1], sys.argv[2]
fs = [f for f in HubApi().get_model_files(rid, recursive=True) if f.get("Type") != "tree"]
bad = []
for f in fs:
    rel = f.get("Path") or f["Name"]
    p = os.path.join(M, rel)
    if not os.path.exists(p) or os.path.getsize(p) != f.get("Size"):
        bad.append((rel, f.get("Size"), os.path.getsize(p) if os.path.exists(p) else "缺"))
print(f"远端 {len(fs)} 个文件，{sum(f.get('Size', 0) for f in fs) / 2**30:.1f} GiB；本地不齐 {len(bad)} 个")
for b in bad:
    print("  ", b)
c = AutoConfig.from_pretrained(M)
print("model_type:", c.model_type, " architectures:", c.architectures)