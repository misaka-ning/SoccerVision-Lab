"""CPU/std-library analysis after all three bounded geometry retests pass.

Reads archived JSON/JSONL only. No model, tensor archive, CUDA, training or
evaluation API is imported. No final output is created before the passed gate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parents[2]
VARIANTS = ("A2", "A3", "A4")
BINS = ("lt16", "16_to_lt32", "32_to_lt96", "ge96")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def percentile(values, probability):
    index = (len(values) - 1) * probability
    left, right = math.floor(index), math.ceil(index)
    return values[left] + (values[right] - values[left]) * (index-left)


def summary(values):
    values = list(values)
    finite = []
    for item in values:
        if item is None:
            continue
        value = float(item)
        if not math.isfinite(value):
            raise ValueError("Non-finite observation in archived analysis input")
        finite.append(value)
    finite.sort()
    return {"count":len(finite), "excluded_null":len(values)-len(finite),
        "mean":fmean(finite) if finite else None,
        "median":percentile(finite,.5) if finite else None,
        "p5":percentile(finite,.05) if finite else None,
        "p95":percentile(finite,.95) if finite else None,
        "min":finite[0] if finite else None,"max":finite[-1] if finite else None}


def ratio(numerator, denominator):
    return numerator/denominator if numerator is not None and denominator is not None and denominator>0 else None


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def group_summaries(collector):
    return {key:summary(values) for key,values in collector.items()}


def add(collector, **metrics):
    for key,value in metrics.items():
        collector[key].append(value)


def process_variant(directory, result):
    levels = {str(layer):defaultdict(list) for layer in (3,4,5)}
    objects = {name:{str(layer):defaultdict(list) for layer in (3,4,5)} for name in BINS}
    presence = {name:{str(layer):defaultdict(list) for layer in (3,4,5)} for name in ("positive","empty")}
    object_counts = defaultdict(int)
    performance = defaultdict(list)
    snapshots = {}
    first = None
    max_internal_mass_difference = 0.0
    max_a4_ratio_error = 0.0
    micro_count = 0
    for row in rows(directory/"batches.jsonl"):
        micro = int(row["micro"])
        if micro in snapshots:
            raise ValueError("Duplicate micro index")
        micro_count += 1
        if first is None:
            first = row
        diagnostics = row["diagnostics"]
        if not row["teacher_all_grad_none"] or row["nan_inf_loss_or_component_gradients"]!=0:
            raise ValueError("Teacher gradient or unscaled non-finite result in a passed archive")
        teacher_hash = hashlib.sha256(json.dumps(diagnostics,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        compact_levels = {}
        loss_sum = sum(level["loss"] for level in row["levels"])
        student_norm_sum = sum(level["student_kd_grad_norm"] for level in row["levels"])
        projector_square_sum = sum(level["projector_kd_grad_norm"]**2 for level in row["levels"])
        det_student = row["det_gradient_components"]["student"]
        for level, diagnostic in zip(row["levels"],diagnostics["levels"]):
            key = str(level["level"])
            batch = diagnostic["batch"]
            geo = batch["teacher_geometry"]
            rho = batch["rho"]
            if geo["invalid_geometry_supported_nonzero_q_positions"]!=0:
                raise ValueError("An invalid supported teacher box has nonzero q")
            relative = level["loss_relative_to_same_feature_A2"]
            add(levels[key], Z=level["Z"], Q_external=batch["Q"], rho_external=rho,
                Q_internal=level["Q"],rho_internal=level["rho"], Msum=batch["Msum"],
                supported_positions=batch["positive_positions"],
                invalid_total=geo["invalid_geometry_positions"],invalid_supported=geo["invalid_geometry_supported_positions"],
                invalid_supported_Msum=geo["invalid_geometry_supported_Msum"],
                invalid_supported_Ma_mass=geo["invalid_geometry_supported_Ma_mass"],
                invalid_supported_Ma_fraction=geo["invalid_geometry_supported_Ma_fraction_of_Z"],
                zero_area_total=geo["zero_area_geometry_positions"],loss=level["loss"],
                same_feature_A2_reference_loss=level["a2_reference_loss"],loss_relative_to_same_feature_A2=relative,
                student_KD_gradient_norm=level["student_kd_grad_norm"],projector_KD_gradient_norm=level["projector_kd_grad_norm"],
                student_KD_gradient_relative_to_det_student=ratio(level["student_kd_grad_norm"],det_student),
                projector_KD_gradient_relative_to_det_student_different_parameters=ratio(level["projector_kd_grad_norm"],det_student),
                loss_relative_to_global_det_loss=ratio(6*level["loss"],row["det_loss"]),
                fraction_of_sum_layer_KD_losses=ratio(level["loss"],loss_sum),
                student_norm_fraction_of_sum_layer_norms_not_additive_contribution=ratio(level["student_kd_grad_norm"],student_norm_sum),
                projector_squared_norm_fraction=ratio(level["projector_kd_grad_norm"]**2,projector_square_sum),
                ordinary_supported_q_mean=batch["q_supported"]["mean"],
                supported_a_mean=geo["classification_response_supported"]["mean"],
                supported_a_median=geo["classification_response_supported"]["median"],
                supported_a_max=geo["classification_response_supported"]["max"],
                mean_coverage_on_supported_positions=ratio(batch["Msum"],batch["positive_positions"]),
                coverage_weighted_a=ratio(batch["Z"],batch["Msum"]),
                high_a_low_q_fraction_of_Ma=batch["high_score_low_quality"]["fraction_of_Ma_mass"],
                delta_relative_to_Z=ratio(level["delta"],level["Z"]),
                effective_mass=level["effective_mass"])
            if level["effective_mass_a3"] is not None:
                max_internal_mass_difference=max(max_internal_mass_difference,abs(level["effective_mass_a3"]-level["effective_mass_a4"]))
            if result["variant"]=="A4" and relative is not None and rho is not None:
                max_a4_ratio_error=max(max_a4_ratio_error,abs(relative-rho))
            compact_levels[key]={"Z":batch["Z"],"Q":batch["Q"],"rho":rho,
                "ordinary_q_mean":batch["q_supported"]["mean"],"effective_mass":level["effective_mass"],
                "invalid_total":geo["invalid_geometry_positions"],"invalid_supported":geo["invalid_geometry_supported_positions"]}
            for image in diagnostic["images"]:
                name="positive" if image["gt_count"] else "empty"
                if name=="empty" and image["rho"] is not None:
                    raise ValueError("Empty GT rho was fabricated")
                add(presence[name][key],rho=image["rho"],Z=image["Z"],Q=image["Q"],Msum=image["Msum"])
        for obj in diagnostics["gt_records"]:
            name=obj["size_bin"]
            if name not in BINS:
                raise ValueError("Unknown augmented per-box size bin")
            object_counts[name]+=1
            for item in obj["levels"]:
                key=str(item["level"])
                q=item["executed_global_q_on_object_support"]
                weighted=item["executed_global_Ma_weighted_q_on_object_support"]
                geo=item["teacher_geometry"]
                # Explicitly do not use the old single-GT-only q/rho fields.
                add(objects[name][key],d640=obj["d640"],global_q_object_mean=q["mean"],
                    global_q_object_median=q["median"],global_q_object_p5=q["p5"],global_q_object_p95=q["p95"],
                    global_q_object_min=q["min"],global_q_object_max=q["max"],
                    global_q_Ma_weighted_object_rho=weighted["mean"],
                    Msum=item["Msum"],supported_positions=item["positive_positions"],
                    mean_coverage_on_supported_positions=ratio(item["Msum"],item["positive_positions"]),
                    supported_a_mean=geo["classification_response_supported"]["mean"],
                    supported_a_median=geo["classification_response_supported"]["median"],
                    supported_a_max=geo["classification_response_supported"]["max"],
                    coverage_weighted_a=ratio(item["Z"],item["Msum"]),
                    invalid_supported=geo["invalid_geometry_supported_positions"],
                    invalid_supported_Ma_mass=geo["invalid_geometry_supported_Ma_mass"],
                    invalid_supported_Ma_fraction=geo["invalid_geometry_supported_Ma_fraction_of_Z"])
        for metric in ("det_loss","kd_loss","det_grad_norm","kd_grad_norm","forward_ms","backward_ms","loader_ms","quality_functions_ms","diagnostic_ms","allocated_bytes"):
            performance[metric].append(row[metric])
            if micro>0:
                performance[metric+"_excluding_first_micro"].append(row[metric])
        add(performance,student_KD_gradient_norm=row["KD_gradient_components"]["student"],
            projector_KD_gradient_norm=row["KD_gradient_components"]["projector"],
            student_KD_relative_to_det_student=ratio(row["KD_gradient_components"]["student"],det_student))
        snapshots[micro]={"batch_sha256":row["batch_sha256"],"teacher_diagnostic_sha256":teacher_hash,
            "teacher_levels":compact_levels,"allocated_bytes":row["allocated_bytes"]}
    attempts=list(rows(directory/"optimizer_attempts.jsonl"))
    if micro_count!=result["counters"]["micro_batches"] or len(attempts)!=result["counters"]["optimizer_attempts"]:
        raise ValueError("JSONL length does not match the completed result counters")
    if sum(bool(item["success"]) for item in attempts)!=10:
        raise ValueError("The bounded run must have exactly ten successful optimizer updates")
    for name,selected in (("successful",[a for a in attempts if a["success"]]),("skipped",[a for a in attempts if not a["success"]])):
        performance[name+"_optimizer_call_ms"]=[item["optimizer_call_ms"] for item in selected]
        performance[name+"_optimizer_window_ms"]=[item["window_ms"] for item in selected]
    return {"counters":result["counters"],"initial":result["initial"],
        "teacher_state_unchanged":result["teacher_state_unchanged"],"EMA":result.get("EMA"),
        "lifecycle":result["lifecycle"],"peak_memory":result["peak_memory"],
        "performance":group_summaries(performance),"levels":{k:group_summaries(v) for k,v in levels.items()},
        "augmented_object_encounters_by_size":dict(object_counts),
        "object_size_groups":{name:{layer:group_summaries(metrics) for layer,metrics in per_layer.items()} for name,per_layer in objects.items()},
        "presence_groups":{name:{layer:group_summaries(metrics) for layer,metrics in per_layer.items()} for name,per_layer in presence.items()},
        "max_internal_A3_A4_effective_mass_difference":max_internal_mass_difference,
        "max_A4_same_feature_loss_ratio_minus_rho_abs":max_a4_ratio_error},snapshots,first


def first_micro_row(row):
    total=sum(item["loss"] for item in row["levels"])
    return {"micro":row["micro"],"batch_sha256":row["batch_sha256"],
        "batch_size":row["diagnostics"]["image_count"],
        "per_layer_gradient_objective_scale_lambda_times_B":6*row["diagnostics"]["image_count"],
        "det_loss":row["det_loss"],"KD_log_loss":row["kd_loss"],
        "det_gradient_components":row["det_gradient_components"],"KD_gradient_components":row["KD_gradient_components"],
        "levels":[{key:item.get(key) for key in ("level","loss","a2_reference_loss","loss_relative_to_same_feature_A2","student_kd_grad_norm","projector_kd_grad_norm","effective_mass","diagnostic_rho")}
                  | {"fraction_of_sum_layer_KD_losses":ratio(item["loss"],total)} for item in row["levels"]]}


def compare_memory(old, new):
    old_rows={int(row["micro"]):row["allocated_bytes"] for row in rows(old/"A2"/"batches.jsonl")}
    common=sorted(set(old_rows)&set(new))
    selected=sorted(({0,8,16,32,48,60,common[-1]} if common else set())&set(common))
    table=[{"micro":micro,"OOM_run_allocated_MiB":old_rows[micro]/2**20,
            "new_A2_allocated_MiB":new[micro]["allocated_bytes"]/2**20} for micro in selected]
    failure=json.loads((old/"A2"/"failure.json").read_text())
    return {"old_run":str(old.relative_to(HERE)),"old_failure_counters":failure["counters"],
        "CUDA_OOM_in_traceback":"OutOfMemoryError" in failure["traceback"],"same_micro_table":table,
        "old_allocated_MiB_per_micro_endpoint_slope":((old_rows[common[-1]]-old_rows[common[0]])/2**20/(common[-1]-common[0])) if len(common)>1 else None,
        "new_allocated_MiB_per_micro_endpoint_slope_same_range":((new[common[-1]]["allocated_bytes"]-new[common[0]]["allocated_bytes"])/2**20/(common[-1]-common[0])) if len(common)>1 else None,
        "meaning":"allocated_bytes is an end-of-micro snapshot after diagnostics; peaks are measured separately; retained instrumentation graph growth is an engineering issue, not FR-KD accuracy evidence"}


def number(value, precision=6):
    return "null" if value is None else f"{value:.{precision}g}"


def markdown(report):
    lines=["# 短程复验的可靠性、损失与梯度分析", "",
        "本报告仅分析64图Train隔离副本上的有界工程复验。三组均须先通过完整结果门禁；不包含Val/Test评估，不支持检测精度或召回—误报收益结论。", "",
        f"来源：`{report['run_directory']}`。JSON保留全部分布的count、null数量、mean、median、p5、p95、min、max及来源哈希。", "",
        "|组|反传微批|optimizer尝试|成功更新|AMP跳步|未缩放非有限计数|峰值allocated MiB|成功step调用中位ms|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,value in report["variants"].items():
        c=value["counters"];lines.append(f"|{name}|{c['backwards']}|{c['optimizer_attempts']}|{c['successful_updates']}|{c['amp_skips']}|{c['unscaled_component_nan_inf']}|{number(value['peak_memory']['allocated_bytes']/2**20)}|{number(value['performance']['successful_optimizer_call_ms']['median'])}|")
    lines += ["", "GradScaler初期scaled overflow/跳步是真实记录，不能隐去或写成全程无异常；未缩放分量损失/梯度有限是另一项事实。成功step调用时间仅覆盖clip/scaler.step/update等受控调用；8微批窗口还含额外autograd.grad与统一诊断，不能作为原生正式训练速度。峰值范围以run记录为准，不能替代机器人推理延迟。", "", "## 公共输入、教师质量与等质量约束", "",
        f"三组同初始化：{report['cross_variant']['same_initialization']}；公共micro数：{report['cross_variant']['common_micro_count']}；公共batch SHA全部一致：{report['cross_variant']['all_batch_hashes_match']}；教师完整诊断SHA全部一致：{report['cross_variant']['all_teacher_diagnostic_hashes_match']}。", "",
        f"公共micro的A3/A4实际有效质量最大绝对差为{number(report['cross_variant']['max_A3_A4_effective_mass_abs_difference'])}。这只要求总质量一致，梯度方向及损失不要求相同。", "",
        "## 首个micro的同起点配对", "",
        "本节D及A2参考均为未乘6B的逐层损失；学生/投影KD梯度范数针对6B×D反传目标，当前B=8，系数为48，且为GradScaler之前的未缩放梯度。两种单位不能混写。", "",
        "|组|层|D|同特征A2参考|D/A2参考|rho(外部)|学生KD梯度范数|投影KD梯度范数|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name,row in report["first_micro_paired"].items():
        for level in row["levels"]:
            lines.append("|"+"|".join([name,"P"+str(level["level"])]+[number(level[key]) for key in ("loss","a2_reference_loss","loss_relative_to_same_feature_A2","diagnostic_rho","student_kd_grad_norm","projector_kd_grad_norm")])+"|")
    p5={name:next(item for item in row["levels"] if item["level"]==5) for name,row in report["first_micro_paired"].items()}
    lines += ["", f"首micro的P5中，A3/A4损失比为{number(p5['A3']['loss']/p5['A4']['loss'])}，学生KD梯度范数比为{number(p5['A3']['student_kd_grad_norm']/p5['A4']['student_kd_grad_norm'])}，投影梯度范数比为{number(p5['A3']['projector_kd_grad_norm']/p5['A4']['projector_kd_grad_norm'])}。相同有效质量没有使梯度相同；这是空间加权改变当前梯度的数值证据，不能把更大的范数解释为更好的检测效果。", "",
        "首micro同输入和同初始化适合检验位置重分配。后续各组发生不同更新，损失与梯度属于不同学生轨迹；比较同特征A2参考可隔离当前状态的权重作用，但跨轨道当前loss相除不能自动归因于q。", "", "## 逐层轨迹摘要", "",
        "下表采用微批中位数；完整分位数见JSON。层级KD损失尚未乘lambda或batch，检测比值按日志口径乘lambda=6；学生梯度是KD分量，与学生检测分量范数比较。", "",
        "|组|层|rho|D/A2参考|KD loss份额|学生KD/det学生范数|投影KD范数|支持无效Ma/Z|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name,value in report["variants"].items():
        for layer,stats in value["levels"].items():
            keys=("rho_external","loss_relative_to_same_feature_A2","fraction_of_sum_layer_KD_losses","student_KD_gradient_relative_to_det_student","projector_KD_gradient_norm","invalid_supported_Ma_fraction")
            lines.append("|"+"|".join([name,"P"+layer]+[number(stats[key]["median"]) for key in keys])+"|")
    lines += ["", "学生三层梯度共享参数，范数不能直接相加当贡献；JSON中的norm fraction只是描述。投影层参数互不重叠，可阅读其平方范数份额。投影/det学生范数涉及不同参数空间，仅给量级，不能解释为方向一致或冲突。", "", "## 按增强后框尺寸的教师质量", "",
        "采用A2共同教师输入序列的对象遇见次数，存在mosaic、重复采样及重叠位置相关性，不能称独立目标数。q取全局式(5)质量限制到该框支持，不混入仅与单GT匹配的旧rho。下表为各对象global-q均值及global-Ma加权rho的中位数；它们不是batch rho，也不是尺寸组损失/梯度贡献。", "",
        "|尺寸|对象遇见次数|层|对象global-q均值中位|对象global-Ma rho中位|Msum中位|支持a均值中位|", "|---|---:|---|---:|---:|---:|---:|"]
    for name,per_layer in report["variants"]["A2"]["object_size_groups"].items():
        count=report["variants"]["A2"]["augmented_object_encounters_by_size"].get(name,0)
        for layer,stats in per_layer.items():
            lines.append("|"+"|".join([name,str(count),"P"+layer]+[number(stats.get(key,{}).get("median")) for key in ("global_q_object_mean","global_q_Ma_weighted_object_rho","Msum","supported_a_mean")])+"|")
    empty=report["variants"]["A2"]["presence_groups"]["empty"]["3"]["rho"]
    positive=report["variants"]["A2"]["presence_groups"]["positive"]["3"]["rho"]
    lines += ["", f"每组共有{positive['count']}次有球图遇见与{empty['excluded_null']}次空GT图遇见；空GT图三层rho均为null，汇总count=0，null不填0。整batch为空次数另见counter。现有JSONL保存了每框/每batch位置分布摘要，没有保存每个q/a位置值，因此本报告给出对象摘要的再分布，不能伪称重建了精确合并位置分位数。图级Small/Occluded/Blurred未分配到框。", "",
        "区分机制时应联合阅读：M支持是否存在、相对Ma质量、合法框的IoU、无效框q0、归一化后的实际loss，以及学生/投影梯度。低a或小M并不直接等于小层级KD，因为Z含相同因子；低rho也不自动等于检测能力下降。", "", "## OOM旧轨迹与修复后显存", "",
        "|micro|旧OOM轨迹allocated MiB|新A2 allocated MiB|", "|---:|---:|---:|"]
    for row in report["memory_comparison"]["same_micro_table"]:
        lines.append(f"|{row['micro']}|{number(row['OOM_run_allocated_MiB'])}|{number(row['new_A2_allocated_MiB'])}|")
    lines += ["", "旧093200失败及其源码/console仍保留。这里对比同micro的末端allocated快照，说明仪器计算图保留导致的增长已与新轨迹区分；快照不是峰值。OOM不重写为方法性能失败，修复后的短程通过也不等于正式训练或完整resume获验收。", "",
        "本分析支持工程数值机制的可追溯检查；A3是否优于等质量A4，仍须同预算正式实验和冻结评估。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=Path("runs/geometry_retest_20261027T093447Z"))
    parser.add_argument("--old-oom-run",type=Path,default=Path("runs/geometry_retest_20261027T093200Z"))
    args=parser.parse_args()
    directory=(HERE/args.run_dir).resolve();old=(HERE/args.old_oom_run).resolve()
    if not directory.is_relative_to(HERE) or not old.is_relative_to(HERE):
        raise ValueError("Only E09 run artifacts are permitted")
    results={}
    # Hard gate before any output creation, including partially complete runs.
    for name in VARIANTS:
        path=directory/name/"result.json"
        if not path.is_file():
            raise SystemExit(f"{name} is incomplete; no analysis outputs written")
        result=json.loads(path.read_text())
        if result.get("status")!="passed" or result.get("counters",{}).get("successful_updates")!=10:
            raise SystemExit(f"{name} has not passed its ten-update gate; no analysis outputs written")
        results[name]=result
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"bounded Train-only engineering reliability/gradient analysis, no accuracy inference",
        "run_directory":str(directory.relative_to(HERE)),"all_three_passed_before_analysis":True,
        "formal_training_started":False,"val_test_metrics_run":False,
        "definitions":{"summary_quantiles":"linear interpolation at (n-1)*p; null ignored and counted",
            "object_encounters":"augmented GT occurrences across microbatches, not independent unique objects",
            "global_quality":"executed_global_q_on_object_support and executed_global_Ma_weighted_q_on_object_support only; never old single-GT rho",
            "available_resolution":"stored per-object/per-batch distribution summaries; raw per-position q/a absent, so no exact pooled-position quantile reconstruction",
            "gradient_scaling":"unscaled component gradients of batch-scaled objectives; GradScaler scaled-overflow skips separately recorded",
            "lambda":6,"optimizer_window":"includes eight microbatches plus extra gradients/diagnostics; not production training speed"},
        "variants":{},"sources":{}}
    snapshots={};first={}
    for name,result in results.items():
        report["variants"][name],snapshots[name],first_row=process_variant(directory/name,result)
        first[name]=first_micro_row(first_row)
        for filename in ("result.json","batches.jsonl","optimizer_attempts.jsonl"):
            path=directory/name/filename;report["sources"][str(path.relative_to(HERE))]=digest(path)
    common=sorted(set.intersection(*(set(value) for value in snapshots.values())))
    same_initial=all(result["initial"]==results["A2"]["initial"] for result in results.values())
    comparisons=[];max_mass=0.0;max_teacher={"Z":0.0,"Q":0.0,"rho":0.0,"ordinary_q_mean":0.0}
    for micro in common:
        entries={name:snapshots[name][micro] for name in VARIANTS}
        sha_match=len({item["batch_sha256"] for item in entries.values()})==1
        teacher_match=len({item["teacher_diagnostic_sha256"] for item in entries.values()})==1
        for layer in ("3","4","5"):
            a3=entries["A3"]["teacher_levels"][layer];a4=entries["A4"]["teacher_levels"][layer]
            max_mass=max(max_mass,abs(a3["effective_mass"]-a4["effective_mass"]))
            for key in max_teacher:
                vals=[item["teacher_levels"][layer][key] for item in entries.values()]
                nonnull=[value for value in vals if value is not None]
                if nonnull:max_teacher[key]=max(max_teacher[key],max(nonnull)-min(nonnull))
        comparisons.append({"micro":micro,"batch_SHA_match":sha_match,"teacher_diagnostic_SHA_match":teacher_match})
    cross={"same_initialization":same_initial,"common_micro_count":len(common),
        "all_batch_hashes_match":all(row["batch_SHA_match"] for row in comparisons),
        "all_teacher_diagnostic_hashes_match":all(row["teacher_diagnostic_SHA_match"] for row in comparisons),
        "teacher_max_abs_numeric_differences":max_teacher,"max_A3_A4_effective_mass_abs_difference":max_mass,
        "micro_checks":comparisons}
    if not common or not same_initial or not cross["all_batch_hashes_match"] or not cross["all_teacher_diagnostic_hashes_match"] or max_mass>3e-6:
        raise ValueError("Paired-input/teacher/effective-mass check failed; no final outputs written")
    report["cross_variant"]=cross
    report["first_micro_paired"]=first
    report["memory_comparison"]=compare_memory(old,snapshots["A2"])
    report["source_script_sha256"]=digest(Path(__file__))
    json_path=HERE/"reliability_gradient_analysis.json"
    markdown_path=HERE/"RELIABILITY_GRADIENT_ANALYSIS.md"
    json_text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    markdown_text=markdown(report)
    json_path.write_text(json_text,encoding="utf-8")
    markdown_path.write_text(markdown_text,encoding="utf-8")
    print(json.dumps({"json":str(json_path),"report":str(markdown_path),"all_three_passed":True,"common_micro_count":len(common),"CUDA_or_models_imported":False}))


if __name__=="__main__":main()
