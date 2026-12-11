"""Research & Metrics Page: Canonical splits, ID vs OOD audit, Adapter shortcut audit, & Failure Gallery."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.ui_helpers import (
    ASSETS_DIR,
    META_DIR,
    load_json_safe,
    render_honest_statement,
    render_page_header,
)
from src.i18n.catalog import t


def _fmt_ci(ci_triplet: object) -> tuple[str, str]:
    if isinstance(ci_triplet, (list, tuple)) and len(ci_triplet) == 3:
        m, lo, hi = ci_triplet
        return f"{float(m) * 100.0:.2f}%", f"[{float(lo) * 100.0:.2f}%, {float(hi) * 100.0:.2f}%]"
    if isinstance(ci_triplet, (int, float)):
        return f"{float(ci_triplet) * 100.0:.2f}%", "-"
    return "-", "-"


def render_research_tab() -> None:
    """Render benchmark tables and failure gallery strictly from saved JSON artifacts."""
    lang = render_page_header("res.header_title", "res.header_sub", key_suffix="research")

    honesty = load_json_safe(META_DIR / "statistics_honesty_audit.json")
    cmp_data = load_json_safe(META_DIR / "val_model_comparison.json")
    metrics_r18 = load_json_safe(META_DIR / "metrics_resnet18.json")
    audit_after = load_json_safe(META_DIR / "field_adapter_audit_after.json")

    tab_ds, tab_mod, tab_ood, tab_pol = st.tabs(
        [
            t("res.tab_dataset", lang),
            t("res.tab_models", lang),
            t("res.tab_ood", lang),
            t("res.tab_policy", lang),
        ]
    )

    col_m = t("res.col_metric", lang)
    col_v = t("res.col_value", lang)
    col_ci = t("res.col_ci", lang)
    col_n = t("res.col_notes", lang)

    with tab_ds:
        hl = honesty.get("headline_metrics_95ci", {})
        pv_v, pv_ci = _fmt_ci(hl.get("pv_onnx_test_accuracy"))
        pd_base = audit_after.get("Config_A_base_ONNX_OFF_OFF", {}).get("plantdoc_full_879", {})
        pd_full = audit_after.get("Config_D_full_debiased_Adapter_Plus_CropGate", {}).get("plantdoc_full_879", {})
        ood_v, ood_ci = _fmt_ci(hl.get("unfamiliar_crops_256_auroc_energy"))

        ds_rows = [
            {col_m: t("res.row_pv_test", lang), col_v: pv_v, col_ci: pv_ci, col_n: t("res.note_r18_base", lang)},
            {col_m: t("res.row_ood_auroc", lang), col_v: ood_v, col_ci: ood_ci, col_n: t("res.note_ood", lang)},
        ]
        for row_key, values, metric, note in (
            ("res.row_plantdoc_base", pd_base, "raw_exact_acc", "Config A"),
            ("res.row_plantdoc_adapter", pd_full, "raw_exact_acc", "Config D"),
            ("res.row_plantdoc_gated", pd_full, "gated_exact_acc", "Config D"),
            ("res.row_plantdoc_abstained", pd_full, "abstain_or_reject_rate", "Config D"),
        ):
            score, interval = _fmt_ci(values.get(metric))
            ds_rows.append({col_m: t(row_key, lang), col_v: score, col_ci: interval, col_n: note})

        st.dataframe(pd.DataFrame(ds_rows), hide_index=True, use_container_width=True)
        if hl.get("cifar10_32x32_note"):
            st.caption(str(hl["cifar10_32x32_note"]))

    with tab_mod:
        models_list = cmp_data.get("models", [])
        if models_list:
            m_rows = [
                {
                    col_m: str(m.get("backbone", "")),
                    col_v: f"{float(m.get('best_val_accuracy', 0.0)) * 100.0:.2f}%",
                    col_ci: t("res.fmt_macro_f1", lang, val=f"{float(m.get('best_val_macro_f1', 0.0)) * 100.0:.2f}"),
                    col_n: f"{float(m.get('checkpoint_size_mb', 0.0)):.2f} MB",
                }
                for m in models_list
            ]
            st.dataframe(pd.DataFrame(m_rows), hide_index=True, use_container_width=True)
        else:
            st.info(t("res.artifact_missing", lang))

        r18_cls = metrics_r18.get("locked_test_classification", {})
        if r18_cls:
            c1, c2 = st.columns(2)
            with c1:
                st.metric(t("res.metric_r18_acc", lang), f"{float(r18_cls.get('accuracy', 0.0)) * 100.0:.2f}%")
            with c2:
                st.metric(t("res.metric_r18_ece", lang), f"{float(metrics_r18.get('locked_test_ece_after', 0.0)):.4f}")

    with tab_ood:
        st.subheader(t("res.adapter_audit_title", lang))
        cfg_d = audit_after.get("Config_D_full_debiased_Adapter_Plus_CropGate", {})
        if cfg_d:
            s_acc = cfg_d.get("grouped_field_seedlings_test", {})
            c_acc = cfg_d.get("composite_diseased_on_soil_80", {})
            b_acc = cfg_d.get("bare_soil_disjoint_onion_plot", {})
            o_acc = cfg_d.get("onion_15_ood", {})

            sv, sci = _fmt_ci(s_acc.get("healthy_or_false_tomato_rate"))
            cv, cci = _fmt_ci(c_acc.get("diseased_gated_missed_as_healthy_rate"))
            bv, bci = _fmt_ci(b_acc.get("abstain_or_reject_rate"))
            ov, oci = _fmt_ci(o_acc.get("abstain_or_reject_rate"))

            audit_rows = [
                {col_m: t("res.row_seedling_recall", lang), col_v: sv, col_ci: sci, col_n: f"n={s_acc.get('n', 0)}"},
                {col_m: t("res.row_composite_miss", lang), col_v: cv, col_ci: cci, col_n: f"n={c_acc.get('n', 0)}"},
                {col_m: t("res.row_soil_reject", lang), col_v: bv, col_ci: bci, col_n: f"n={b_acc.get('n', 0)}"},
                {col_m: t("res.row_onion_reject", lang), col_v: ov, col_ci: oci, col_n: f"n={o_acc.get('n', 0)}"},
            ]
            st.dataframe(pd.DataFrame(audit_rows), hide_index=True, use_container_width=True)

        st.subheader(t("res.failure_title", lang))
        gal_dir = ASSETS_DIR / "failure_gallery"
        gal_imgs = sorted(gal_dir.glob("*.*"))[:4] if gal_dir.is_dir() else []
        if gal_imgs:
            gcols = st.columns(len(gal_imgs))
            for col, gp in zip(gcols, gal_imgs):
                with col:
                    st.image(str(gp), caption=t("res.failure_case_header", lang, name=gp.name), width="stretch")

    with tab_pol:
        st.subheader(t("res.ablation_title", lang))
        decomp = honesty.get("decomposed_systems_A_to_E", {})
        if decomp:
            id_sys = decomp.get("ID_only", {})
            ood_sys = decomp.get("OOD_crops_256_only", {})
            sys_rows = []
            for sys_key in id_sys:
                id_ev, _ = _fmt_ci(id_sys[sys_key].get("mean_expected_cost"))
                ood_un, ood_ci = _fmt_ci(ood_sys.get(sys_key, {}).get("unnecessary_intervention_rate"))
                sys_rows.append(
                    {
                        col_m: sys_key,
                        col_v: t("res.fmt_ood_spray", lang, val=ood_un),
                        col_ci: ood_ci,
                        col_n: t("res.fmt_id_cost", lang, val=id_sys[sys_key].get("mean_expected_cost", ["-"])[0]),
                    }
                )
            st.dataframe(pd.DataFrame(sys_rows), hide_index=True, use_container_width=True)
        if honesty.get("ablation_audit_note"):
            st.caption(str(honesty["ablation_audit_note"]))

    render_honest_statement(lang)
