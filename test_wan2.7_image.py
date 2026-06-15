# -*- coding: utf-8 -*-
"""
压测 wan2.7-image-pro 接口：统计 10 次调用的平均时延、P90 时延、最长时延。
"""
import os
import time
import math
import traceback

import dashscope
from dashscope.aigc.image_generation import ImageGeneration
from dashscope.api_entities.dashscope_response import Message

dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'

api_key = os.getenv("DASHSCOPE_API_KEY")

# 调用次数
TOTAL_RUNS = 10

message = Message(
    role="user",
    content=[
        {
            "image": "https://streamlit.oss-cn-shenzhen.aliyuncs.com/image/landscape_512x512.png"
        },
        {
            "text": "帮我编辑图片，将天空改成蓝色白云晴空万里的样子"
        }
    ]
)


def percentile(sorted_values, p):
    """
    线性插值法计算百分位数（与 numpy.percentile 默认行为一致）。
    sorted_values: 已升序排序的列表
    p: 0~100
    """
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    d0 = sorted_values[int(f)] * (c - k)
    d1 = sorted_values[int(c)] * (k - f)
    return d0 + d1


def call_once(idx):
    """单次调用，返回 (耗时秒, 是否成功, 错误信息)。失败也计入统计便于观察。"""
    t0 = time.time()
    try:
        rsp = ImageGeneration.call(
            model='wan2.7-image',
            api_key=api_key,
            messages=[message],
            prompt_extend= False,
            thinking_mode = False,
            size = "768*768"
            # enable_sequential=True,
            # n=4,
            # size="2K",
        )
        elapsed = time.time() - t0
        status = getattr(rsp, "status_code", None)
        ok = status == 200
        err = None if ok else f"status_code={status}, message={getattr(rsp, 'message', '')}"
        print(f"[{idx:02d}] 耗时 {elapsed:.3f}s  status={status}  ok={ok}")
        # 打印每次请求的完整返回报文
        try:
            import json as _json
            payload = rsp if isinstance(rsp, dict) else getattr(rsp, "__dict__", str(rsp))
            print(f"[{idx:02d}] 返回报文: {_json.dumps(payload, ensure_ascii=False, default=str, indent=2)}")
        except Exception:
            print(f"[{idx:02d}] 返回报文(原始): {rsp}")
        return elapsed, ok, err
    except Exception as e:
        elapsed = time.time() - t0
        print(f"[{idx:02d}] 耗时 {elapsed:.3f}s  异常: {e}")
        traceback.print_exc()
        return elapsed, False, str(e)


def main():
    print(f"---- 开始压测 {TOTAL_RUNS} 次 wan2.7-image ----")
    latencies = []
    success = 0
    failures = []
    overall_start = time.time()

    for i in range(1, TOTAL_RUNS + 1):
        elapsed, ok, err = call_once(i)
        latencies.append(elapsed)
        if ok:
            success += 1
        else:
            failures.append((i, err))

    total_wall = time.time() - overall_start

    sorted_lat = sorted(latencies)
    avg = sum(latencies) / len(latencies)
    p50 = percentile(sorted_lat, 50)
    p90 = percentile(sorted_lat, 90)
    p99 = percentile(sorted_lat, 99)
    max_lat = max(latencies)
    min_lat = min(latencies)

    print("\n==================== 统计结果 ====================")
    print(f"总调用次数 : {TOTAL_RUNS}")
    print(f"成功次数   : {success}")
    print(f"失败次数   : {len(failures)}")
    print(f"墙上时间   : {total_wall:.3f}s")
    print(f"最短时延   : {min_lat:.3f}s")
    print(f"平均时延   : {avg:.3f}s")
    print(f"P50 时延   : {p50:.3f}s")
    print(f"P90 时延   : {p90:.3f}s")
    print(f"P99 时延   : {p99:.3f}s")
    print(f"最长时延   : {max_lat:.3f}s")
    print(f"逐次时延   : {[round(x, 3) for x in latencies]}")

    if failures:
        print("\n失败明细：")
        for idx, err in failures:
            print(f"  #{idx}: {err}")


if __name__ == "__main__":
    main()
