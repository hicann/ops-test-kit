# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""cross_check: 三方交叉校验（NPU / golden / third_party）。

分块实现：三方 astype 提升与全部掩码/误差数组均在块内（O(CHUNK_SIZE)），
mare 为块间 running max（精确）、mere/rmse 为 float64 分块累加（与全量
fp32 mean 有 ~1e-7 相对漂移，远小于比值阈值）、diff 只保留各路径 top-K
（仅 _log_diff_output 消费）。
"""

import math

import numpy as np

from ....utilities.dtypes import is_float_dtype, resolve_numpy_dtypes
from .registry import CHUNK_SIZE, FAIL_REASONS, ComparisonBase, EachCompareResult, _TopK, register_comparison
from .ulp import scan_ulp_triplet

_NAN_INF_MISMATCH_DETAIL = (
    "at some NaN/Inf positions, NPU differs from both golden and third_party while golden and third_party agree"
)
_NAN_INF_REVIEW_DETAIL = "golden/NPU/third_party all differ and require manual review"


def fold_to_output_dtype(a, output_dtype):
    """把参照值按**声明的输出 dtype** 往返一次，取其在该 dtype 下可表示的值。

    为何需要：golden_mode=Promote（cross_check 恒走）下 golden 的 **输出 dtype 也被抬档**
    （kernel/golden.py 的 Promote 段按 DTYPE_PROMOTE_MAP 改写 context.output_dtypes：
    bf16/fp16→fp32、fp32→fp64），且此后**无人把它降回**——__normalize_goldens 在 dtype
    不等时只施加溢出语义（clip/置 inf-nan），kernel/compare.py 只转被测输出。于是特殊位
    的「同为有限且数值相等」判定在比 bf16 的被测与 fp32 的 golden，**结构上恒不成立**
    （实测 1016 vs 1016.26996、12032 vs 12052.904，差值恰是 1 个窄档 ULP 量级）。
    折叠后二者同在窄档取值，该判定才按设计生效。

    用法限定：只服务特殊位「有限且数值相等」这一项。
      · 不折叠 **Path B 的比值** —— 那里的分母正需要抬档 golden 当高精度基准，降档等于
        撤销 Promote。
      · 不参与 nan/inf/finite 分类 —— 窄档放不下的有限值折叠后会成 ±inf（如 fp32 的
        3.4e38 → fp16 inf），拿它去分类会凭空改变非有限语义；而 golden 送进比对器前已由
        __normalize_goldens / _apply_overflow_semantics 按输出 dtype 施加过溢出语义，
        该情形本不会出现。
      · 不改调用方的数组（astype 返回新对象）。
    """
    if not is_float_dtype(output_dtype):
        return a
    try:
        nd = np.dtype(resolve_numpy_dtypes(output_dtype))
    except (TypeError, RuntimeError):
        return a  # 该 dtype 无 numpy 承载（缺 ml_dtypes 等）——保持原值，不改变既有行为
    if nd == a.dtype:
        return a
    with np.errstate(over="ignore", invalid="ignore"):
        return a.astype(nd).astype(a.dtype)


def safe_div(num, den, err):
    """三比值的除法:分母一律夹小值域阈值 err。

    精度标准:正常值域的 mare/mere/rmse 三比值,分母按 dtype 取的 small_value
    (见 resolve.py)夹底。err 既防除零,也保证竞品误差落在噪声地板以下时不把比值
    放大——固定常数会让判定随输出量级漂移。
    """
    if np.isnan(num) or np.isnan(den):
        return float("inf")
    if np.isinf(num) and np.isinf(den):
        return 1.0  # both overflow -> ratio=1 (consistent)
    if np.isinf(num):
        return float("inf")  # NPU overflow, third_party finite -> NPU worse
    if num == 0 and den == 0:
        return 1.0  # both perfect match -> ratio=1 (consistent)
    return float(num / max(den, err))


def _topk_list(topk: _TopK) -> list:
    r = topk.result()
    return r.tolist() if r is not None else []


class _ScanState:
    """分块扫描累计量（special/large/small 三路径）。"""

    __slots__ = (
        "has_special_error",
        "has_special_review",
        "special_review_indices",
        "n_large",
        "rn_sum",
        "rp_sum",
        "rn_max",
        "rp_max",
        "sq_n",
        "sq_p",
        "party_all_invalid",
        "err_target",
        "err_third",
        "top_large",
        "top_small",
    )

    def __init__(self, k: int):
        self.has_special_error = False
        self.has_special_review = False
        self.special_review_indices = []
        self.n_large = 0
        self.rn_sum = 0.0
        self.rp_sum = 0.0
        self.rn_max = float("-inf")
        self.rp_max = float("-inf")
        self.sq_n = 0.0
        self.sq_p = 0.0
        self.party_all_invalid = True
        self.err_target = 0
        self.err_third = 0
        self.top_large = _TopK(k)
        self.top_small = _TopK(k)


@register_comparison(["cross_check"])
class CrossCheckComparison(ComparisonBase):
    STANDARD_NAME = "cross_check"

    def _precheck(self):
        """三方前置校验：third_party 元素数与 output 不一致 → FAIL（异长会
        IndexError/ValueError，空输出 vs 非空三方是位数不匹配）；third_party
        缺失时不短路，空输出也走 compare_impl 的 GOLDEN_FAILURE。output 与
        golden 的元素数校验由基类统一处理。"""
        if self.third_party is None:
            return None
        if self.third_party.size != self.output.size:
            precision = f"{self.output.size} vs {self.golden.size} vs {self.third_party.size}"
            log = f"Output {self.output_idx} size is different among output/golden/third_party: {precision}\n"
            return EachCompareResult(precision, None, False, log)
        return super()._precheck()

    def compare_impl(self) -> EachCompareResult:
        t, g, b = self.output, self.golden, self.third_party
        if b is None:
            return EachCompareResult(
                "GOLDEN_FAILURE",
                is_pass=False,
                standard=self.STANDARD_NAME,
                metrics={
                    "standard": self.STANDARD_NAME,
                    "pass": False,
                    "level": self.tol_options.get("level"),
                    "reason": FAIL_REASONS["third_party_unavailable"],
                },
            )

        # 从 FP32 起逐个提升，避免直接合并不支持相互提升的 FP8、FP16 和 BF16。
        T = np.dtype(np.float32)
        for array in (t, g, b):
            T = np.promote_types(T, array.dtype)
        sv = {"small_value": self.tol_options["small_value"], "small_value_atol": self.tol_options["small_value_atol"]}
        limits = {
            "mare": self.tol_options["mare_ratio"],
            "mere": self.tol_options["mere_ratio"],
            "rmse": self.tol_options["rmse_ratio"],
        }

        state = _ScanState(self.MAX_DIFF_OUTPUT)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s in range(0, t.size, CHUNK_SIZE):
                self._scan_chunk(
                    t[s : s + CHUNK_SIZE].astype(T, copy=False),
                    g[s : s + CHUNK_SIZE].astype(T, copy=False),
                    b[s : s + CHUNK_SIZE].astype(T, copy=False),
                    s,
                    sv,
                    state,
                )

        large_result = self._assemble_large(state, sv, limits)
        small_result = self._assemble_small(state)

        # 三方 ULP 明细（观测指标，不参与判定）：按输出 dtype 网格计算两两
        # 整数 ULP 距离，挂 metrics["ulp"] 过 pipe 回传——主进程 write_row
        # 摘出写 compare_detail.csv（口径与生命周期详见 comparison/ulp.py）。
        # golden_is_third_party：--golden-mode XPU 时 golden≡third_party（同一
        # 份数据），据此宽表对无 CPU 参与的两列渲染 N/A（检视意见 P2）。
        ulp_payload = scan_ulp_triplet(t, g, b, self.output_dtype, golden_is_third_party=np.shares_memory(g, b))

        reason = self._build_reason(state, small_result, large_result)
        passed = reason is None
        metrics = self._build_metrics(limits, sv, large_result, small_result, passed, reason)
        metrics["ulp"] = ulp_payload
        if state.has_special_review:
            # 有限值超差可能是主因，复检仍需知道存在三方互异的特殊位。
            metrics["nan_inf_ambiguous"] = True

        diff_idx = large_result.diff_idx + small_result.diff_idx
        return EachCompareResult(
            "PASS" if passed else "FAIL",
            is_pass=passed,
            diff_index=np.array(diff_idx, dtype=int) if not passed and diff_idx else None,
            log=self._review_log(state.special_review_indices),
            standard=self.STANDARD_NAME,
            metrics=metrics,
        )

    def _scan_chunk(self, tc, gc, bc, s, sv, state: _ScanState):
        """单块三路径扫描：special 交叉校验 / large 比值累计 / small 误差计数。"""
        finite = np.isfinite(tc) & np.isfinite(gc) & np.isfinite(bc)
        # 确定错误已出现且复核示例已收满，才可跳过后续特殊位；
        # 尚未发现复核位时继续扫描，避免 MAX_DIFF_OUTPUT=0 漏标三方互异。
        remaining = self.MAX_DIFF_OUTPUT - len(state.special_review_indices)
        if not finite.all() and (not state.has_special_error or not state.has_special_review or remaining > 0):
            error_mask, review_mask = self._classify_special_positions(tc, gc, bc, ~finite, self.output_dtype)
            state.has_special_error = state.has_special_error or bool(error_mask.any())
            if review_mask.any():
                state.has_special_review = True
                if remaining:
                    state.special_review_indices.extend((np.flatnonzero(review_mask)[:remaining] + s).tolist())
        large = finite & (np.abs(gc) >= sv["small_value"])
        small = finite & (np.abs(gc) < sv["small_value"])

        if large.any():
            tn, gn, bn = tc[large], gc[large], bc[large]
            rel_n = np.abs(tn - gn) / (np.abs(gn) + 1e-7)
            rel_p = np.abs(bn - gn) / (np.abs(gn) + 1e-7)
            state.n_large += int(tn.size)
            state.rn_sum += float(rel_n.sum(dtype=np.float64))
            state.rp_sum += float(rel_p.sum(dtype=np.float64))
            state.rn_max = max(state.rn_max, float(rel_n.max()))
            state.rp_max = max(state.rp_max, float(rel_p.max()))
            state.sq_n += float(np.square((tn - gn).astype(np.float64)).sum())
            state.sq_p += float(np.square((bn - gn).astype(np.float64)).sum())
            # third_party 在本块 large 位全 inf/nan（算子数学溢出，如 npu_quant_matmul
            # 用负 scale）——与全量 np.all 语义一致：逐块求全、块间求与
            state.party_all_invalid = state.party_all_invalid and bool(np.all(np.isinf(rel_p) | np.isnan(rel_p)))
            d = np.abs(tn - gn)
            mis = d > 0
            if mis.any():
                state.top_large.add(d[mis], (np.flatnonzero(large) + s)[mis])

        if small.any():
            ts, gs, bs = tc[small], gc[small], bc[small]
            state.err_target += int(np.sum(np.abs(ts - gs) > sv["small_value_atol"]))
            state.err_third += int(np.sum(np.abs(bs - gs) > sv["small_value_atol"]))
            d = np.abs(ts - gs)
            mis = d > 0
            if mis.any():
                state.top_small.add(d[mis], (np.flatnonzero(small) + s)[mis])

    @staticmethod
    def _classify_special_positions(t, g, b, special_mask, output_dtype=None):
        """分类 NaN/Inf 位置，返回（确定错误掩码，人工复核掩码）。

        NPU 对上任意一方即通过；否则两份参照一致为确定错误，互异则需复核。
        """
        gq = fold_to_output_dtype(g, output_dtype)

        def matches_golden(x, xq):
            # 仅有限值按输出 dtype 比较，避免折叠溢出的值误匹配原始 Inf。
            finite = np.isfinite(x) & np.isfinite(g)
            return (np.isnan(x) & np.isnan(g)) | np.where(finite, xq == gq, x == g)

        tb_match = (t == b) | (np.isnan(t) & np.isnan(b))
        fail = special_mask & ~(tb_match | matches_golden(t, t))
        if not fail.any():
            return fail, fail
        bg_match = matches_golden(b, fold_to_output_dtype(b, output_dtype))
        return fail & bg_match, fail & ~bg_match

    @staticmethod
    def _assemble_large(state: _ScanState, sv, limits) -> "_LargeResult":
        """Path B-1: 大值域 mare/mere/rmse 三比值判定（分块累计量 → 三比值）。"""
        if state.n_large == 0:
            return _LargeResult(ratio_ok=True, diff_idx=[])
        if state.party_all_invalid:
            # ratio 不参与判定，只看 target vs golden
            return _LargeResult(ratio_ok=True, diff_idx=_topk_list(state.top_large))

        mare_ratio = safe_div(state.rn_max, state.rp_max, sv["small_value"])
        mere_ratio = safe_div(state.rn_sum / state.n_large, state.rp_sum / state.n_large, sv["small_value"])
        rmse_npu = math.sqrt(state.sq_n / state.n_large)
        rmse_party = math.sqrt(state.sq_p / state.n_large)
        rmse_ratio = safe_div(rmse_npu, rmse_party, sv["small_value"])

        exceeded = []
        if mare_ratio > limits["mare"]:
            exceeded.append(f"mare({mare_ratio:.2f}>{limits['mare']})")
        if mere_ratio > limits["mere"]:
            exceeded.append(f"mere({mere_ratio:.2f}>{limits['mere']})")
        if rmse_ratio > limits["rmse"]:
            exceeded.append(f"rmse({rmse_ratio:.2f}>{limits['rmse']})")

        return _LargeResult(
            ratio_ok=not exceeded,
            mare=mare_ratio,
            mere=mere_ratio,
            rmse=rmse_ratio,
            exceeded=exceeded,
            diff_idx=_topk_list(state.top_large),
        )

    @staticmethod
    def _assemble_small(state: _ScanState) -> "_SmallResult":
        """Path B-2: 小值域 ErrorCount 比值判定。"""
        small_ratio = state.err_target / max(state.err_third, 1)
        return _SmallResult(
            ok=small_ratio <= 2.0,
            err_target=state.err_target,
            err_third=state.err_third,
            ratio=small_ratio,
            diff_idx=_topk_list(state.top_small),
        )

    @staticmethod
    def _build_reason(state, small_result, large_result):
        reason = None
        if state.has_special_error:
            reason = f"{FAIL_REASONS['nan_inf_mismatch']}: {_NAN_INF_MISMATCH_DETAIL}"
        elif not small_result.ok:
            reason = FAIL_REASONS["small_value_exceeded"].format(ratio=f"{small_result.ratio:.2f}>2.0")
        elif not large_result.ratio_ok:
            reason = FAIL_REASONS["ratio_exceeded"].format(exceeded=", ".join(large_result.exceeded))

        if state.has_special_review:
            review_reason = FAIL_REASONS["nan_inf_ambiguous"]
            if reason:
                position_word = "other" if state.has_special_error else "separate"
                return f"{reason}; at {position_word} NaN/Inf positions, {_NAN_INF_REVIEW_DETAIL}"
            return review_reason
        return reason

    def _build_metrics(self, limits, sv, large_result, small_result, passed, reason):
        metrics = {
            "standard": self.STANDARD_NAME,
            "level": self.tol_options.get("level"),
            "config": {
                "mare": limits["mare"],
                "mere": limits["mere"],
                "rmse": limits["rmse"],
                "small_value": sv["small_value"],
                "small_value_atol": sv["small_value_atol"],
            },
            "result": {
                "mare": float(large_result.mare) if large_result.mare is not None else None,
                "mere": float(large_result.mere) if large_result.mere is not None else None,
                "rmse": float(large_result.rmse) if large_result.rmse is not None else None,
                "small_err_cnt_target": small_result.err_target,
                "small_err_cnt_third": small_result.err_third,
                "small_err_ratio": float(small_result.ratio),
            },
            "pass": passed,
        }
        if reason:
            metrics["reason"] = reason
        return metrics

    def _review_log(self, indices):
        if not indices:
            return ""
        t, g, b = self.output, self.golden, self.third_party
        log = (
            f"Output {self.output_idx} [WARNING] Compare Difference length {len(indices)}: "
            f"{FAIL_REASONS['nan_inf_ambiguous']}\n"
        )
        for i in indices:
            log += f"  Index: {i:06d} Diff: golden(g)={float(g[i])} NPU(t)={float(t[i])} third_party(b)={float(b[i])}\n"
        return log

    def _log_diff_output(self, diff_index, diff_order=None):
        """Three-party diff (NPU/golden/third_party + |t-g| + |b-g|), worst-first.
        large positions use %.6e, small positions use %.10e (small values need
        more digits). [L]/[S] tag distinguishes large/small in each row."""
        log = ""
        if diff_index is None or len(diff_index) == 0:
            return log
        t, g, b = self.output, self.golden, self.third_party
        small_value = self.tol_options.get("small_value", 1e-7)
        n = len(diff_index)
        log += f"Output {self.output_idx} Compare Difference length {n} ({diff_order or 'worst-first'})\n"
        for idx in range(n):
            i = int(diff_index[idx])
            tv, gv, bv = float(t[i]), float(g[i]), float(b[i])
            is_small = abs(gv) < small_value
            fmt = "%.10e" if is_small else "%.6e"
            tag = "S" if is_small else "L"
            log += (
                f"Index: {idx:03d} RealIndex: {i:06d} [{tag}] "
                f"NPU(t)={fmt % tv} golden(g)={fmt % gv} third_party(b)={fmt % bv} "
                f"|t-g|={fmt % abs(tv - gv)} |b-g|={fmt % abs(bv - gv)}\n"
            )
        return log


class _LargeResult:
    __slots__ = ("ratio_ok", "mare", "mere", "rmse", "exceeded", "diff_idx")

    def __init__(self, ratio_ok, mare=None, mere=None, rmse=None, exceeded=None, diff_idx=None):
        self.ratio_ok = ratio_ok
        self.mare = mare
        self.mere = mere
        self.rmse = rmse
        self.exceeded = exceeded or []
        self.diff_idx = diff_idx or []


class _SmallResult:
    __slots__ = ("ok", "err_target", "err_third", "ratio", "diff_idx")

    def __init__(self, ok, err_target, err_third, ratio, diff_idx):
        self.ok = ok
        self.err_target = err_target
        self.err_third = err_third
        self.ratio = ratio
        self.diff_idx = diff_idx or []
