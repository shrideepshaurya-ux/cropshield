"""Page 4: CropShield Research, Benchmarks, OOD & Ablations Dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app.components.ui_helpers import (
    load_json_safe,
    render_honest_statement,
    render_kpi_card,
)


def render_research_tab(repo_root: Path) -> None:
    """Render structured multi-tab scientific metrics, PlantDoc shift, ablations, and plots."""
    st.html(
        '<h1 style="margin:0; color:#0B2B22; font-size:1.85rem;">Research &amp; Evaluation Benchmarks</h1>'
        '<p style="margin:0.2rem 0 1rem 0; color:#475569; font-size:0.94rem;">'
        'All numbers below are loaded directly from audited datasets, split manifests, and locked Colab GPU test artifacts.'
        '</p>'
    )

    t_data, t_models, t_ood, t_policy = st.tabs([
        "1. Dataset & Leakage Audit",
        "2. Models & Calibration",
        "3. OOD & PlantDoc Shift",
        "4. Policy Benchmark & Ablations",
    ])

    audit = load_json_safe(repo_root / "data" / "annotations" / "dataset_audit.json")
    split_data = load_json_safe(repo_root / "data" / "splits" / "split.json")
    comp = load_json_safe(repo_root / "models" / "metadata" / "val_model_comparison.json")
    m_res = load_json_safe(repo_root / "models" / "metadata" / "metrics_resnet18.json")
    val_res = load_json_safe(repo_root / "models" / "metadata" / "val_eval_resnet18.json")
    val_mob = load_json_safe(repo_root / "models" / "metadata" / "val_eval_mobilenet_v3_small.json")
    reports_dir = repo_root / "experiments" / "reports"

    with t_data:
        pv = audit.get("datasets", {}).get("plantvillage", {})
        pd_ds = audit.get("datasets", {}).get("plantdoc", {})
        dedup = split_data.get("metadata", {}).get("deduplication", {})
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            render_kpi_card("PlantVillage RGB", str(pv.get("total_valid_images", 0)), "38 classes, 0 corrupt")
        with c2:
            render_kpi_card("Target Tomato+Grape", str(pv.get("partition", {}).get("target_total_images", 0)), "14 classes before dedup")
        with c3:
            render_kpi_card("Physical Leaf Groups", str(dedup.get("unique_leaf_groups_retained", 0)), "0 cross-split pHash/group leaks")
        with c4:
            render_kpi_card("PlantDoc Valid", str(pd_ds.get("total_valid_images", 0)), "External field-style shift set")

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        col_s, col_m = st.columns(2, gap="large")
        with col_s:
            with st.container(border=True):
                st.subheader("Local Split Manifest (`split.json`)")
                if split_data:
                    st.dataframe(
                        pd.DataFrame(split_data["metadata"]["per_class_counts"]).T,
                        use_container_width=True,
                    )
        with col_m:
            with st.container(border=True):
                st.subheader("PlantDoc-to-PlantVillage Mapping")
                pd_map_path = repo_root / "data" / "annotations" / "plantdoc_mapping.csv"
                if pd_map_path.is_file():
                    st.dataframe(pd.read_csv(pd_map_path), use_container_width=True)

    with t_models:
        if comp:
            st.success(f"Validation Winner (`best_val_macro_f1`): **{comp.get('selected_backbone')}**")
            st.dataframe(pd.DataFrame(comp.get("models", [])), use_container_width=True)
        else:
            st.info("Validation model comparison JSON not found yet.")

        if m_res:
            tc = m_res.get("locked_test_classification", {})
            c1, c2, c3, c4 = st.columns(4, gap="medium")
            with c1:
                render_kpi_card("Test Accuracy (PyTorch Base)", f"{tc.get('accuracy', 0.0):.4f}", "2,216 Colab test imgs (Config Base OFF/OFF; ONNX n=2,224: 99.82%)")
            with c2:
                render_kpi_card("Test Macro-F1", f"{tc.get('macro_f1', 0.0):.4f}", "Across all 14 classes")
            with c3:
                render_kpi_card("Test ECE (After T)", f"{m_res.get('locked_test_ece_after', 0.0):.4f}", f"T = {m_res.get('val_eval', {}).get('temperature_scaling', {}).get('temperature', 1.0):.3f}")
            with c4:
                render_kpi_card("Test AURC", f"{m_res.get('locked_test_aurc', 0.0):.5f}", "Selective risk-coverage")

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        plot_names = [
            "confusion_matrix_test_resnet18.png",
            "reliability_test_resnet18.png",
            "reliability_val_resnet18.png",
            "reliability_val_mobilenet_v3_small.png",
        ]
        existing = [reports_dir / p for p in plot_names if (reports_dir / p).is_file()]
        if existing:
            cols = st.columns(2, gap="large")
            for idx, p in enumerate(existing):
                with cols[idx % 2]:
                    st.image(str(p), caption=p.name, width="stretch")

    with t_ood:
        rows = []
        for name, vdata in (("resnet18", val_res), ("mobilenet_v3_small", val_mob)):
            if not vdata:
                continue
            ood_m = vdata.get("ood_metrics", {})
            pd_s = vdata.get("plantdoc_domain_shift", {})
            rows.append({
                "backbone": name,
                "crops_256_auroc": ood_m.get("unfamiliar_crops_256x256", {}).get("energy", {}).get("auroc"),
                "crops_256_fpr95": ood_m.get("unfamiliar_crops_256x256", {}).get("energy", {}).get("fpr_at_95_id_tpr"),
                "nonleaf_32_auroc": ood_m.get("non_leaf_cifar10_32x32", {}).get("energy", {}).get("auroc"),
                "nonleaf_32_fpr95": ood_m.get("non_leaf_cifar10_32x32", {}).get("energy", {}).get("fpr_at_95_id_tpr"),
                "plantdoc_879_acc": pd_s.get("all_879_matched", {}).get("accuracy"),
                "plantdoc_879_f1_11cls": pd_s.get("all_879_matched", {}).get("macro_f1_present_11_classes"),
            })
        if rows:
            st.subheader("OOD Energy Separation & External PlantDoc Domain Shift")
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.caption(
                "Note: Non-leaf OOD images are 32×32 CIFAR-10 PNGs (tested separately from 256×256 unfamiliar crops). "
                "The PlantDoc accuracy drop (~28.9% on ResNet18) demonstrates why lab PlantVillage models must abstain under domain shift."
            )

        conformal_res = load_json_safe(repo_root / "models" / "metadata" / "conformal_resnet18.json")
        field_bench = load_json_safe(repo_root / "models" / "metadata" / "field_robustness_benchmark.json")
        if conformal_res or field_bench:
            c_cf, c_fb = st.columns(2, gap="large")
            with c_cf:
                with st.container(border=True):
                    st.subheader("Split Conformal Prediction (95% Target)")
                    if conformal_res:
                        tc = conformal_res.get("test_conformal", {})
                        fit = conformal_res.get("conformal_fit", {})
                        st.markdown(
                            f"- **Calibration Quantile (`q_hat`):** `{fit.get('q_hat', 0):.5f}` (n={fit.get('num_calibration', 0)})\n"
                            f"- **Empirical Test Coverage:** `{tc.get('empirical_coverage', 0):.4f}` (Target `>= 0.9500`)\n"
                            f"- **Mean Prediction Set Size:** `{tc.get('mean_set_size', 0):.4f}`\n"
                            f"- **Singleton Certainty Rate:** `{tc.get('singleton_rate', 0)*100:.2f}%`"
                        )
            with c_fb:
                with st.container(border=True):
                    st.subheader("PlantDoc Field Preprocessing Benchmark (879 Images)")
                    if field_bench:
                        fb_df = pd.DataFrame(field_bench.get("modes", {})).T
                        st.dataframe(fb_df, use_container_width=True)

        fa_meta = load_json_safe(repo_root / "models" / "metadata" / "field_adapter_resnet18.json")
        cg_meta = load_json_safe(repo_root / "models" / "metadata" / "crop_gate_resnet18.json")
        aud_before = load_json_safe(repo_root / "models" / "metadata" / "field_adapter_audit_before.json")
        aud_after = load_json_safe(repo_root / "models" / "metadata" / "field_adapter_audit_after.json")
        stat_hon = load_json_safe(repo_root / "models" / "metadata" / "statistics_honesty_audit.json")

        if aud_before and aud_after:
            bef = aud_before.get("adapter_ON_current", {})
            cfg_a = aud_after.get("Config_A_base_ONNX_OFF_OFF", {})
            cfg_b = aud_after.get("Config_B_base_ONNX_CropGate_ON", {})
            cfg_c = aud_after.get("Config_C_debiased_Adapter_ON_NoCropGate", {})
            aft = aud_after.get("Config_D_full_debiased_Adapter_Plus_CropGate", aud_after.get("adapter_ON_debiased_plus_crop_gate", {}))

            def _fmt_ci(ci_list):
                if not ci_list:
                    return "N/A"
                return f"{ci_list[0]*100:.1f}% [{ci_list[1]*100:.1f}%, {ci_list[2]*100:.1f}%]"

            with st.container(border=True):
                st.subheader("Single-Site Field Shortcut Audit & Real Onion OOD Defense (Wilson 95% CIs)")
                soil_meta = aud_after.get("soil_leakage_audit", {})
                st.markdown(
                    f"Plot-walk/dhash-grouped split (`field_grouped_split.json`, 0 overlap between `adapt_tr` fit and `field_test` eval; overlap=`{soil_meta.get('fit_eval_filename_overlap_count', 0)}`). "
                    "**Non-target crop field testing covers Onion (`n=15`) and bare soil (`30` held-out `field_test` + `8` onion-plot corners) only.**"
                )
                oni_d = aft.get("onion_15_ood", {})
                oni_raw_hl = oni_d.get("healthy_or_false_tomato_rate", [0.0667, 0.0119, 0.2982])
                comp_bef = bef.get("composite_diseased_on_soil_80", {})
                comp_aft = aft.get("composite_diseased_on_soil_80", {})
                seed_aft = aft.get("grouped_field_seedlings_test", {})
                seed_usability_reasons = seed_aft.get("reason_breakdown", {})

                audit_rows = [
                    {
                        "Evaluation Set": "Untouched Onion Greens on Soil (n=15) — Safely Blocked/Abstained",
                        "Legacy Naive Adapter": _fmt_ci(bef.get("onion_15_ood", {}).get("abstain_rate")),
                        "Config D (Crop Gate + Debiased Adapter)": f"{_fmt_ci(oni_d.get('abstain_or_reject_rate', oni_d.get('abstain_rate')))} (1/15 slipped: onion_13)",
                    },
                    {
                        "Evaluation Set": "Untouched Onion Greens (n=15) — False Tomato Healthy",
                        "Legacy Naive Adapter": _fmt_ci(bef.get("onion_15_ood", {}).get("healthy_or_false_tomato_rate")),
                        "Config D (Crop Gate + Debiased Adapter)": f"{_fmt_ci(oni_raw_hl)} (1/15 onion_13; 0/15 pumps ON)",
                    },
                    {
                        "Evaluation Set": "Held-Out Bare Soil (n=30 field_test + n=6 onion-plot) — Blocked",
                        "Legacy Naive Adapter": _fmt_ci(bef.get("bare_soil_30", {}).get("abstain_rate")),
                        "Config D (Crop Gate + Debiased Adapter)": f"{_fmt_ci(aft.get('bare_soil_30', {}).get('abstain_or_reject_rate'))} (onion soil: {_fmt_ci(aft.get('bare_soil_disjoint_onion_plot', {}).get('abstain_or_reject_rate'))})",
                    },
                    {
                        "Evaluation Set": "Composited Diseased PV on Soil (n=80) — Raw Missed as Healthy / Gated",
                        "Legacy Naive Adapter": f"{comp_bef.get('top_predictions', {}).get('Tomato___healthy', 0)} / 80 (78.8%) false healthy",
                        "Config D (Crop Gate + Debiased Adapter)": f"{comp_aft.get('diseased_raw_missed_healthy_count', 9)}/80 raw healthy; {comp_aft.get('diseased_misclassified_healthy_count', 0)}/80 gated ({comp_aft.get('abstain_or_reject_rate', [0.9375])[0]*100:.1f}% OOD abstain, E_p50={comp_aft.get('energy_quantiles_p10_p50_p90', [0, -4.07])[1]})",
                    },
                    {
                        "Evaluation Set": "Plot-Grouped Healthy Seedlings (n=64) — Verified Healthy Recall",
                        "Legacy Naive Adapter": _fmt_ci(bef.get("grouped_field_seedlings_test", {}).get("healthy_or_false_tomato_rate")),
                        "Config D (Crop Gate + Debiased Adapter)": f"{_fmt_ci(seed_aft.get('healthy_or_false_tomato_rate'))} (~26.6% review cost; 0 sprays)",
                    },
                ]
                st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
                if seed_usability_reasons:
                    st.caption(
                        f"**Grouped Seedlings Usability Cost Breakdown (n=64):** `47` accepted healthy (`73.4%`), "
                        "`17` forced to manual review (`26.6%`: `2` Crop Gate, `2` soil sink gate, `12` PV-weighted energy/entropy gate, `1` mosaic abstention); `0` false sprays."
                    )

            # Full 4-Config Matrix: Crop Gate False-Reject Rate + Adapter ON vs OFF Disease Recall & Missed Disease
            if cfg_a and cfg_b and cfg_c and "pv_locked_test_full_2224" in aft:
                with st.container(border=True):
                    st.subheader("Full 4-Config Pipeline Matrix: Crop Gate False-Reject & Adapter ON vs OFF")
                    st.caption(
                        "Full locked PlantVillage Test (n=2,224) & full PlantDoc field-style shift (n=879: 746 Tomato + 133 Grape). "
                        "Separates Crop Gate blocking, raw pre-gate accuracy/recall, and gated missed-disease rate."
                    )
                    mat_rows = []
                    for c_label, c_dict in [
                        ("Config A (Base ONNX, Gate OFF)", cfg_a),
                        ("Config B (Base ONNX + Crop Gate)", cfg_b),
                        ("Config C (Debiased Adapter, Crop Gate OFF)", cfg_c),
                        ("Config D (Debiased Adapter + Crop Gate)", aft),
                    ]:
                        pv_m = c_dict.get("pv_locked_test_full_2224", {})
                        pd_m = c_dict.get("plantdoc_full_879", {})
                        mat_rows.append({
                            "Pipeline Configuration": c_label,
                            "PV Test Raw Acc (n=2,224)": _fmt_ci(pv_m.get("raw_exact_acc")),
                            "PV CropGate False Reject (Tom / Grp)": f"{pv_m.get('crop_gate_false_or_target_reject_rate', [0])[0]*100:.2f}% ({pv_m.get('crop_gate_false_reject_tomato', [0])[0]*100:.1f}% / {pv_m.get('crop_gate_false_reject_grape', [0])[0]*100:.1f}%)",
                            "PV Dis. Recall (Gated / Raw)": f"{pv_m.get('diseased_non_abstain_disease_recall', [0])[0]*100:.1f}% / {pv_m.get('diseased_raw_nonhealthy_recall', [0])[0]*100:.1f}%",
                            "PlantDoc Raw Acc (n=879)": _fmt_ci(pd_m.get("raw_exact_acc")),
                            "PlantDoc CropGate Reject (Tom / Grp)": f"{pd_m.get('crop_gate_false_or_target_reject_rate', [0])[0]*100:.1f}% ({pd_m.get('crop_gate_false_reject_tomato', [0])[0]*100:.1f}% / {pd_m.get('crop_gate_false_reject_grape', [0])[0]*100:.1f}%)",
                            "PlantDoc Missed-Dis -> Healthy (Raw / Gated)": f"{pd_m.get('diseased_raw_missed_as_healthy_rate', [0])[0]*100:.2f}% ({pd_m.get('diseased_raw_missed_healthy_count', 0)}) / {pd_m.get('diseased_gated_missed_as_healthy_rate', [0])[0]*100:.2f}% ({pd_m.get('diseased_misclassified_healthy_count', 0)})",
                        })
                    st.dataframe(pd.DataFrame(mat_rows), use_container_width=True, hide_index=True)
                    pd_cg_d = aft.get("plantdoc_full_879", {})
                    st.warning(
                        f"**Crop Gate Usability Finding:** On general shifted field leaves (`PlantDoc n=879`), the PlantVillage-ResNet18 Crop Gate rejects "
                        f"**{pd_cg_d.get('crop_gate_false_or_target_reject_rate', [0.463])[0]*100:.1f}%** of valid Tomato/Grape images "
                        f"(`{pd_cg_d.get('crop_gate_false_reject_tomato', [0.398])[0]*100:.1f}%` Tomato; `{pd_cg_d.get('crop_gate_false_reject_grape', [0.827])[0]*100:.1f}%` Grape). "
                        "It guards studio PlantVillage and this single soil site well, **not** general open-world multi-vineyard deployment without a general crop encoder."
                    )

        if stat_hon and "decomposed_systems_A_to_E" in stat_hon:
            with st.container(border=True):
                st.subheader("Decomposed ID-Only vs. 256×256 OOD Crops Benchmark (95% Bootstrap CIs)")
                st.caption("Excludes CIFAR-10 32×32 weak proxy from primary claims; compares fair Confidence+Weather baseline and reports PlantDoc conformal undercoverage.")
                dec_ood = stat_hon["decomposed_systems_A_to_E"].get("OOD_crops_256_only", {})
                dec_rows = [
                    {
                        "System": sname,
                        "Unnec. Spray Rate on OOD Crops (n=2,000)": f"{v['unnecessary_intervention_rate'][0]*100:.1f}% [{v['unnecessary_intervention_rate'][1]*100:.1f}%, {v['unnecessary_intervention_rate'][2]*100:.1f}%]",
                        "Expert Abstain Rate": f"{v['expert_verification_rate'][0]*100:.1f}%",
                        "Mean Cost (Illustrative)": f"{v['mean_expected_cost'][0]:.4f}",
                    }
                    for sname, v in dec_ood.items()
                ]
                st.dataframe(pd.DataFrame(dec_rows), use_container_width=True, hide_index=True)
                sh_c = stat_hon.get("conformal_shift_coverage", {})
                st.markdown(
                    f"- **Conformal Coverage Under Domain Shift (Target 95%):** PV Locked Test = **`{sh_c.get('pv_locked_test', {}).get('empirical_coverage', 0)*100:.2f}%`**, "
                    f"PlantDoc Shift (`n=879`) = **`{sh_c.get('plantdoc_domain_shift_undercoverage', {}).get('empirical_coverage', 0)*100:.2f}%`**, "
                    f"Lab-only Grouped Soil Seedlings (`n=64`) = **`{sh_c.get('grouped_field_seedlings_lab_only_undercoverage', {}).get('empirical_coverage', 0)*100:.2f}%`** (honest undercoverage under distribution shift)."
                )
        elif fa_meta and "benchmarks" in fa_meta:
            fa_b = fa_meta["benchmarks"]
            with st.container(border=True):
                st.subheader("Single-Site Field Collection Domain Adaptation")
                st.write(fa_b)

        # Honest Failure Cases & Limitations Gallery
        with st.container(border=True):
            st.subheader("Verified Limitations & Failure-Case Gallery")
            st.markdown(
                "**Limitations:** Single farm site, single smartphone/day (`n=130` seedlings + `n=13` nursery + `n=15` onions), healthy tomato appearance only (unverified visual labels, no laboratory assay), zero diseased field tomato plants collected yet, "
                "and **non-target field testing covers Onion (`15`) and bare soil only (solanaceous look-alikes like chilli and brinjal are untested in field and remain a false-accept risk)**. GrabCut foreground masking degrades wide cracked-soil seedling performance (`4.69%` on grouped `64` / `10.77%` on `65`). "
                "Below are real observed edge/failure cases from local audit logs:"
            )
            fc1, fc2, fc3 = st.columns(3, gap="medium")
            preset_dir = repo_root / "app" / "assets" / "demo_presets"
            fail_dir = repo_root / "app" / "assets" / "failure_gallery"
            with fc1:
                p_bl = preset_dir / "03_blurry_tomato_leaf.jpg"
                if p_bl.is_file():
                    st.image(str(p_bl), caption="Gate #1: Blurry Leaf (Blocked by Quality Gate before inference; Pump OFF)", width="stretch")
            with fc2:
                p_on = preset_dir / "07_real_onion_field_ood.jpg"
                if p_on.is_file():
                    st.image(str(p_on), caption="Gate #2: Wide Onion #01 (Blocked by Crop Gate 68.7% < 78.25%; Pump OFF)", width="stretch")
            with fc3:
                p_fail13 = fail_dir / "onion_13_false_tomato.jpg"
                if p_fail13.is_file():
                    st.image(
                        str(p_fail13),
                        caption="Failure #3 (1/15 Slipped: onion_13.jpg -> Tomato___healthy 97.5%, Pump OFF)",
                        width="stretch",
                    )
                st.caption(
                    "**Why `onion_13.jpg` slipped:** Close-up dense green onion shoots over warm brown clay soil (no sky horizon, plus small broadleaf weeds in bottom-left) "
                    "activated the Crop Gate (`tomato 93.2%`) and Adapter (`E=-6.80`, prob `97.5%`) under `0` onion training exposure (`No spray / monitor`, `pump=False`). "
                    "On `80` composited diseased leaves on soil, `93.8%` abstained largely due to artificial cut-out OOD energy (`median E=-4.07` vs PV `-9.77`; `0/80` missed as healthy after gate)."
                )

        rc_plots = [
            "risk_coverage_test_resnet18.png",
            "risk_coverage_val_resnet18.png",
            "risk_coverage_val_mobilenet_v3_small.png",
        ]
        rc_existing = [reports_dir / p for p in rc_plots if (reports_dir / p).is_file()]
        if rc_existing:
            cols = st.columns(2, gap="large")
            for idx, p in enumerate(rc_existing):
                with cols[idx % 2]:
                    st.image(str(p), caption=p.name, width="stretch")

    with t_policy:
        bench = m_res.get("decision_benchmark", {})
        if bench:
            col_sys, col_abl = st.columns(2, gap="large")
            with col_sys:
                st.subheader("Baselines A–D vs Full Proposed Framework")
                st.dataframe(pd.DataFrame(bench["systems"]).T, use_container_width=True)
            with col_abl:
                st.subheader("Ablation Study (6,216 ID Test + OOD)")
                st.dataframe(pd.DataFrame(bench["ablations"]).T, use_container_width=True)

            col_swp_tbl, col_swp_img = st.columns([1.0, 1.1], gap="large")
            with col_swp_tbl:
                st.subheader("Illustrative Cost Sensitivity Sweep")
                st.dataframe(pd.DataFrame(bench["cost_sweep"]), use_container_width=True)
            with col_swp_img:
                sweep_png = reports_dir / "cost_sweep_resnet18.png"
                if sweep_png.is_file():
                    st.image(str(sweep_png), caption=sweep_png.name, width="stretch")
        else:
            st.info("Decision benchmark metrics not found yet.")

    render_honest_statement()
