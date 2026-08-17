import os
import re
import sys
import itertools
import difflib
import glob
import math
from multiprocessing import Pool, cpu_count
from collections import defaultdict

# ---------- 相似度参数 ----------
SIM_THRESHOLD = 0.7          # 最终精确相似度阈值
PRE_FILTER_JACCARD = 0.4     # bigram Jaccard 预过滤阈值（越高过滤越狠）
CHUNK_SIZE = 200             # 每个子任务处理的组 i 块大小（可根据内存调整）

# ---------- 可选导入快速相似度库 ----------
try:
    from rapidfuzz import fuzz as rfuzz
    USE_RAPIDFUZZ = True
    print("检测到 rapidfuzz，将使用快速相似度计算。")
except ImportError:
    USE_RAPIDFUZZ = False
    print("未检测到 rapidfuzz，使用内置 difflib（可安装 rapidfuzz 提速：pip install rapidfuzz）")


# ---------- 文件读取 ----------
def get_txt_files():
    cwd = os.getcwd()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    files_cwd = sorted(glob.glob(os.path.join(cwd, "*.txt")))
    files_script = sorted(glob.glob(os.path.join(script_dir, "*.txt")))
    all_files = list(dict.fromkeys(files_cwd + files_script))
    return all_files[:4]

def read_file(path):
    for enc in ('utf-8', 'utf-8-sig', 'gbk', 'big5'):
        try:
            with open(path, 'r', encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法读取文件: {path}")


# ---------- 文本预处理 ----------
def strip_chat_prefix(line):
    line = re.sub(r'^\s*\[[^\]]+\]\s*', '', line)
    line = re.sub(r'^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}(:\d{2})?\s*', '', line)
    return line.strip()

def split_orders(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    keyword_re = re.compile(r'年级|科目|地点|地址|报酬|薪资|课酬|课时|时间|次数|学生情况|学生|老师要求|教员要求')
    marker_re = re.compile(r'家教单|辅导单|【|单子')
    blocks = []
    current = []
    for line in lines:
        content = strip_chat_prefix(line)
        kws = set(keyword_re.findall(content))
        has_marker = bool(marker_re.search(content))
        if not current:
            if has_marker or len(kws) >= 2:
                current.append(content)
        else:
            if has_marker or len(kws) >= 3:
                blocks.append('\n'.join(current))
                current = [content]
            else:
                current.append(content)
    if current:
        blocks.append('\n'.join(current))
    if len(blocks) <= 1:
        parts = re.split(r'\n\s*\n', text)
        blocks = [p.strip() for p in parts if p.strip()]
    return blocks

FIELD_PATTERNS = [
    ('年级科目', re.compile(r'(?:年级科目|辅导科目|科目|年级)[:：\s]*([^\n,，;；|]+)')),
    ('辅导地点', re.compile(r'(?:辅导地点|授课地点|地点|地址)[:：\s]*([^\n,，;；|]+)')),
    ('课时报酬', re.compile(r'(?:课时报酬|课酬|报酬|薪资|工资|价格|费用)[:：\s]*([^\n,，;；|]+)')),
    ('时间次数', re.compile(r'(?:时间次数|上课时间|时间|次数|频率)[:：\s]*([^\n,，;；|]+)')),
    ('学生情况', re.compile(r'(?:学生情况|学员情况|学生信息|学生)[:：\s]*([^\n,，;；|]+)')),
    ('老师要求', re.compile(r'(?:老师要求|教员要求|要求)[:：\s]*([^\n,，;；|]+)')),
]

def order_to_text(block):
    parts = []
    for label, pattern in FIELD_PATTERNS:
        m = pattern.search(block)
        if m:
            val = m.group(1).strip()
            if val:
                parts.append(f"{label}:{val}")
    if parts:
        return ' | '.join(parts)
    return re.sub(r'\s+', ' ', block).strip()

def normalize(text):
    return re.sub(r'[\W_]+', '', text).lower()

def get_bigrams(s):
    return set(s[i:i+2] for i in range(len(s)-1))

def jaccard(set1, set2):
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    inter = len(set1 & set2)
    union = len(set1 | set2)
    return inter / union if union else 0.0


# ---------- 相似度计算函数 ----------
def is_similar_str(na, nb, ba, bb):
    """判断两个归一化字符串是否相似，包含多级过滤"""
    # 1. 长度过滤
    len_a, len_b = len(na), len(nb)
    if len_a == 0 or len_b == 0:
        return False
    if 2 * min(len_a, len_b) / (len_a + len_b) < SIM_THRESHOLD:
        return False

    # 2. bigram Jaccard 过滤
    if jaccard(ba, bb) < PRE_FILTER_JACCARD:
        return False

    # 3. 精确相似度（使用 rapidfuzz 或 difflib）
    if USE_RAPIDFUZZ:
        return rfuzz.ratio(na, nb) / 100.0 >= SIM_THRESHOLD
    else:
        sm = difflib.SequenceMatcher(None, na, nb)
        if sm.quick_ratio() < SIM_THRESHOLD:
            return False
        return sm.ratio() >= SIM_THRESHOLD


# ---------- 子任务处理函数 ----------
def _process_chunk(args):
    """处理组 i 的一个块与组 j 的全部元素比较"""
    i, j, start_i, end_i, elems_i, elems_j = args
    # 预计算块内元素的归一化和 bigram
    norm_i = [normalize(e) for e in elems_i[start_i:end_i]]
    bg_i = [get_bigrams(s) for s in norm_i]
    # 组 j 的全部预计算
    norm_j = [normalize(e) for e in elems_j]
    bg_j = [get_bigrams(s) for s in norm_j]

    local_i_to_j = set()
    local_j_to_i = set()

    for a_global, (na, ba) in enumerate(zip(norm_i, bg_i), start=start_i):
        for b_global, (nb, bb) in enumerate(zip(norm_j, bg_j)):
            if is_similar_str(na, nb, ba, bb):
                local_i_to_j.add(a_global)
                local_j_to_i.add(b_global)

    return (i, j, local_i_to_j, local_j_to_i)


# ---------- 主计算函数 ----------
def calc_all_match_maps(groups):
    """并行计算所有组对的匹配索引映射，返回 match_i_to_j 和 match_j_to_i"""
    group_count = len(groups)
    tasks = []

    # 为每个组对生成多个块任务
    for i in range(group_count):
        for j in range(i+1, group_count):
            elems_i = groups[i]
            elems_j = groups[j]
            n_i = len(elems_i)
            # 将组 i 分成多个块
            for start in range(0, n_i, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, n_i)
                tasks.append((i, j, start, end, elems_i, elems_j))

    print(f"总共生成 {len(tasks)} 个子任务，开始并行计算...")

    # 初始化结果字典
    match_i_to_j = {}
    match_j_to_i = {}
    for i in range(group_count):
        for j in range(i+1, group_count):
            match_i_to_j[(i, j)] = set()
            match_j_to_i[(i, j)] = set()

    num_proc = min(cpu_count(), len(tasks))
    if num_proc <= 1:
        # 单进程
        for task in tasks:
            i, j, li, lj = _process_chunk(task)
            match_i_to_j[(i, j)].update(li)
            match_j_to_i[(i, j)].update(lj)
            print(f"  组{i+1} vs 组{j+1} (块 {task[2]}-{task[3]}) 完成")
    else:
        with Pool(num_proc) as pool:
            for idx, (i, j, li, lj) in enumerate(pool.imap_unordered(_process_chunk, tasks), 1):
                match_i_to_j[(i, j)].update(li)
                match_j_to_i[(i, j)].update(lj)
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"  已完成 {idx}/{len(tasks)} 个子任务")

    # 打印每个组对的匹配数量
    print("\n各组合匹配索引数量：")
    for i in range(group_count):
        for j in range(i+1, group_count):
            print(f"  组{i+1} vs 组{j+1}: 组{i+1}中有 {len(match_i_to_j[(i,j)])} 条, 组{j+1}中有 {len(match_j_to_i[(i,j)])} 条")

    return match_i_to_j, match_j_to_i


# ---------- 重合度计算 ----------
def calc_overlap(groups, match_i_to_j, match_j_to_i):
    results = {}
    group_count = len(groups)

    for n in range(2, group_count + 1):
        combos = list(itertools.combinations(range(group_count), n))
        combo_details = []
        combo_rates = []

        for combo in combos:
            rates = []
            intersections = []

            for base_idx in combo:
                base_elements = groups[base_idx]
                other_indices = [j for j in combo if j != base_idx]

                if not base_elements:
                    cnt = 0
                    rate = 0.0
                else:
                    # 求 base_idx 在所有 other_indices 中都有相似项的索引交集
                    common = None
                    for other_idx in other_indices:
                        if base_idx < other_idx:
                            match_set = match_i_to_j.get((base_idx, other_idx), set())
                        else:
                            match_set = match_j_to_i.get((other_idx, base_idx), set())
                        if common is None:
                            common = set(match_set)
                        else:
                            common = common & match_set
                    cnt = len(common)
                    rate = cnt / len(base_elements)

                intersections.append(cnt)
                rates.append(rate)

            avg = sum(rates) / len(rates) if rates else 0.0
            combo_rates.append(avg)
            combo_details.append({
                'combo': combo,
                'intersections': intersections,
                'rates': rates,
                'avg': avg,
                'sizes': [len(groups[i]) for i in combo],
            })

        overall = sum(combo_rates) / len(combo_rates) if combo_rates else 0.0
        results[n] = {
            'overall': overall,
            'details': combo_details,
            'combo_count': len(combos),
        }
    return results


# ---------- 输出 ----------
def print_results(groups, results):
    print("\n读取到的单子数量：")
    for i, g in enumerate(groups, 1):
        print(f"  组{i}: {len(g)} 单")
    print(f"\n相似度阈值：{SIM_THRESHOLD}")
    print("\n" + "=" * 70)
    print("汇总表")
    print("-" * 70)
    print(f"{'n重重合度':<12}{'组合数':<8}{'平均重合率':<12}")
    for n in sorted(results):
        r = results[n]
        label = f"{n}重"
        print(f"{label:<12}{r['combo_count']:<8}{r['overall']:.4f}")
    print("=" * 70)
    print("详细表")
    print("=" * 70)
    for n in sorted(results):
        r = results[n]
        print(f"\n【{n}重重合度】")
        for d in r['details']:
            combo_label = '-'.join(str(i + 1) for i in d['combo'])
            inter_parts = []
            rate_parts = []
            for idx, i in enumerate(d['combo']):
                inter_parts.append(f"组{i + 1}:{d['intersections'][idx]}/{d['sizes'][idx]}")
                rate_parts.append(f"组{i + 1}:{d['rates'][idx]:.4f}")
            inter_str = ', '.join(inter_parts)
            rate_str = ', '.join(rate_parts)
            print(f"  {combo_label}: 交集 {inter_str}; 比例 {rate_str}; 平均={d['avg']:.4f}")


# ---------- 主程序 ----------
def main():
    paths = get_txt_files()
    if len(paths) < 4:
        print("错误：没有找到足够的 txt 文件（需要4个）。")
        print(f"当前目录: {os.getcwd()}")
        print(f"脚本目录: {os.path.dirname(os.path.abspath(__file__))}")
        return

    print("将使用以下文件：")
    for i, p in enumerate(paths, 1):
        print(f"  组{i}: {p}")

    groups = []
    for path in paths:
        try:
            text = read_file(path)
            blocks = split_orders(text)
            elements = [order_to_text(b) for b in blocks]
            elements = [e for e in elements if e]
            groups.append(elements)
        except Exception as e:
            print(f"读取文件 {path} 出错：{e}")
            groups.append([])

    # 计算所有组对的匹配索引
    match_i_to_j, match_j_to_i = calc_all_match_maps(groups)

    # 计算重合度
    results = calc_overlap(groups, match_i_to_j, match_j_to_i)
    print_results(groups, results)


if __name__ == '__main__':
    main()