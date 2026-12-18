"""Sentinel-ML White-Label Interactive Dashboard (Streamlit pure HTTP client of FastAPI).

Supports English (EN) and Spanish (ES) interface switching from the sidebar.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "").strip()
API_HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

st.set_page_config(
    page_title="Sentinel-ML | Predictive Anomaly Monitoring",
    page_icon="📡",
    layout="wide",
)

TEXTS: dict[str, dict[str, str]] = {
    "EN": {
        "subtitle": "Open-source, YAML-configurable time-series monitoring & explainable anomaly detection",
        "system_status": "System Status",
        "api_connected": "API Connected",
        "api_error": "Cannot reach FastAPI at",
        "no_assets": "No assets configured in `configs/assets/`.",
        "monitored_asset": "Monitored Asset",
        "type": "Type",
        "sensors": "Sensors",
        "active_model": "Active Model",
        "untrained": "None (untrained)",
        "tab_train": "1. Configuration & Training",
        "tab_monitor": "2. Time-Series & Live Test",
        "tab_explain": "3. SHAP Explainability",
        "tab_alerts": "4. Alert Log & Feedback",
        "tab_drift": "5. Data Drift Monitor",
        "drift_header": "Distribution Drift Monitor (PSI & KS-Test)",
        "drift_window": "Analysis Window (hours)",
        "drift_retrain_warn": "Severe distribution drift detected. Retraining the model is recommended.",
        "drift_moderate_info": "Moderate drift detected in one or more sensors. Monitor closely.",
        "drift_stable_ok": "Telemetry distributions are stable relative to the training baseline.",
        "drift_no_model": "Train a model first to enable data drift monitoring.",
        "psi_chart_title": "Population Stability Index (PSI) by Sensor",
        "health_index_title": "Asset Health Index (0-100%)",
        "ttt_title": "Time-to-Threshold Trend Projections (RUL Proxy)",
        "tab_builder": "6. Asset Builder & Report",
        "report_header": "Executive Shift Report (Print-Ready HTML)",
        "report_btn": "Generate & Download HTML Report",
        "builder_header": "No-Code Visual Asset YAML Creator",
        "builder_code": "Asset Code (e.g. MOTOR-02)",
        "builder_type": "Equipment Type",
        "builder_desc": "Description",
        "builder_interval": "Expected Sampling Interval (sec)",
        "builder_sensors_hint": "Define your sensors below (min_physical < max_physical):",
        "builder_create_btn": "Create & Register Asset YAML",
        "builder_created": "created and registered! Reloading selector...",
        "train_header": "Train Model for",
        "algo_mode": "ML Algorithm Mode",
        "algo_help": "Use isolation_forest without labels, or random_forest when CSV includes true_label (0/1).",
        "upload_csv": "Upload historical telemetry CSV",
        "use_sample": "Use local synthetic sample",
        "train_btn": "Train & Promote Model",
        "retrain_db_btn": "Retrain from Database (Human-in-the-Loop)",
        "retrain_db_spinner": "Retraining from stored SQL telemetry and operator feedback...",
        "warn_upload": "Upload a CSV file or select the synthetic sample.",
        "training_spinner": "Ingesting telemetry, computing rolling features, and training model...",
        "train_success": "trained and promoted!",
        "train_fail": "Training failed",
        "registry_header": "Model Registry History",
        "no_models": "No models registered yet for this asset.",
        "monitor_header": "Telemetry & Live Inference",
        "no_telemetry": "No telemetry stored yet. Train a model with CSV data or send a live reading below.",
        "live_sim_header": "Live Inference Simulator (`POST /api/v1/predict`)",
        "eval_btn": "Evaluate Reading",
        "predict_fail": "Prediction failed",
        "explain_header": "Root-Cause Attribution (SHAP TreeExplainer)",
        "no_alerts_asset": "No alerts recorded yet for this asset.",
        "select_alert": "Select Alert to Inspect",
        "message_label": "Message",
        "contrib_title": "Relative Sensor Contribution (%)",
        "contrib_axis": "Contribution (%)",
        "alerts_header": "Alert Log & Operator Feedback (Human-in-the-Loop)",
        "filter_sev": "Filter by Severity",
        "filter_type": "Filter by Alert Type",
        "export_csv": "Export Alert Log (CSV)",
        "review_header": "Review Alert (Feeds Supervised Retraining)",
        "alert_id": "Alert ID",
        "verdict": "Operator Verdict",
        "save_review": "Save Review",
        "review_saved": "marked as",
        "review_fail": "Failed to save review",
        "no_alerts_filter": "No alerts matching the current filters.",
    },
    "ES": {
        "subtitle": "Plataforma abierta y configurable por YAML para monitoreo y detección explicable de anomalías",
        "system_status": "Estado del Sistema",
        "api_connected": "API Conectada",
        "api_error": "No se puede conectar con FastAPI en",
        "no_assets": "No hay activos configurados en `configs/assets/`.",
        "monitored_asset": "Activo Monitoreado",
        "type": "Tipo",
        "sensors": "Sensores",
        "active_model": "Modelo Activo",
        "untrained": "Ninguno (sin entrenar)",
        "tab_train": "1. Configuración y Entrenamiento",
        "tab_monitor": "2. Series de Tiempo y Prueba en Vivo",
        "tab_explain": "3. Explicabilidad SHAP",
        "tab_alerts": "4. Bitácora de Alertas y Feedback",
        "tab_drift": "5. Monitoreo de Data Drift",
        "drift_header": "Monitoreo de Deriva de Datos (PSI y Test KS)",
        "drift_window": "Ventana de Análisis (horas)",
        "drift_retrain_warn": "Deriva severa detectada. Se recomienda reentrenar el modelo.",
        "drift_moderate_info": "Deriva moderada detectada en uno o más sensores. Vigilar de cerca.",
        "drift_stable_ok": "Las distribuciones de telemetría son estables respecto al entrenamiento.",
        "drift_no_model": "Entrena primero un modelo para habilitar el monitoreo de Data Drift.",
        "psi_chart_title": "Índice de Estabilidad Poblacional (PSI) por Sensor",
        "health_index_title": "Índice de Salud del Activo (0-100%)",
        "ttt_title": "Proyección de Tiempo a Umbral Crítico (RUL Ligero)",
        "tab_builder": "6. Creador de Activos y Reporte",
        "report_header": "Reporte Ejecutivo de Turno (HTML listo para imprimir/PDF)",
        "report_btn": "Generar y Descargar Reporte HTML",
        "builder_header": "Creador Visual de Activos YAML (Sin Código)",
        "builder_code": "Código de Activo (ej. MOTOR-02)",
        "builder_type": "Tipo de Equipo",
        "builder_desc": "Descripción",
        "builder_interval": "Intervalo de Muestreo Esperado (seg)",
        "builder_sensors_hint": "Define los sensores abajo (min_physical < max_physical):",
        "builder_create_btn": "Crear y Registrar Activo YAML",
        "builder_created": "creado y registrado. Recargando selector...",
        "train_header": "Entrenar Modelo para",
        "algo_mode": "Modo de Algoritmo ML",
        "algo_help": "Usa isolation_forest sin etiquetas, o random_forest si el CSV incluye la columna true_label (0/1).",
        "upload_csv": "Cargar CSV histórico de telemetría",
        "use_sample": "Usar muestra sintética local",
        "train_btn": "Entrenar y Promover Modelo",
        "retrain_db_btn": "Reentrenar desde Base de Datos (Human-in-the-Loop)",
        "retrain_db_spinner": "Reentrenando desde telemetría SQL y feedback del operador...",
        "warn_upload": "Carga un archivo CSV o selecciona la muestra sintética.",
        "training_spinner": "Ingiriendo telemetría, calculando variables temporales y entrenando el modelo...",
        "train_success": "entrenado y promovido correctamente.",
        "train_fail": "Error en el entrenamiento",
        "registry_header": "Historial de Versiones de Modelos",
        "no_models": "Aún no hay modelos registrados para este activo.",
        "monitor_header": "Telemetría e Inferencia en Vivo",
        "no_telemetry": "Aún no hay lecturas almacenadas. Entrena con un CSV o envía una lectura en vivo abajo.",
        "live_sim_header": "Simulador de Inferencia en Vivo (`POST /api/v1/predict`)",
        "eval_btn": "Evaluar Lectura",
        "predict_fail": "Error en la predicción",
        "explain_header": "Atribución de Causa Raíz (SHAP TreeExplainer)",
        "no_alerts_asset": "Aún no hay alertas registradas para este activo.",
        "select_alert": "Seleccionar Alerta a Inspeccionar",
        "message_label": "Mensaje",
        "contrib_title": "Contribución Relativa por Sensor (%)",
        "contrib_axis": "Contribución (%)",
        "alerts_header": "Bitácora de Alertas y Feedback del Operador (Human-in-the-Loop)",
        "filter_sev": "Filtrar por Severidad",
        "filter_type": "Filtrar por Tipo de Alerta",
        "export_csv": "Exportar Bitácora (CSV)",
        "review_header": "Revisar Alerta (Alimenta Reentrenamiento Supervisado)",
        "alert_id": "ID de Alerta",
        "verdict": "Dictamen del Operador",
        "save_review": "Guardar Revisión",
        "review_saved": "marcada como",
        "review_fail": "Error al guardar la revisión",
        "no_alerts_filter": "No hay alertas que coincidan con los filtros actuales.",
    },
}


def api_get(path: str, params: dict | None = None):
    with httpx.Client(base_url=API_BASE_URL, headers=API_HEADERS, timeout=30.0) as client:
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()


def api_get_text(path: str, params: dict | None = None) -> str:
    with httpx.Client(base_url=API_BASE_URL, headers=API_HEADERS, timeout=30.0) as client:
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.text


def api_post_json(path: str, payload: dict):
    with httpx.Client(base_url=API_BASE_URL, headers=API_HEADERS, timeout=30.0) as client:
        resp = client.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()


def api_patch_json(path: str, payload: dict):
    with httpx.Client(base_url=API_BASE_URL, headers=API_HEADERS, timeout=30.0) as client:
        resp = client.patch(path, json=payload)
        resp.raise_for_status()
        return resp.json()


def api_train(asset_code: str, mode: str, file_name: str, file_bytes: bytes):
    with httpx.Client(base_url=API_BASE_URL, headers=API_HEADERS, timeout=120.0) as client:
        resp = client.post(
            "/api/v1/train",
            data={"asset_code": asset_code, "mode": mode},
            files={"file": (file_name, file_bytes, "text/csv")},
        )
        resp.raise_for_status()
        return resp.json()


def api_retrain_from_db(asset_code: str, mode: str):
    with httpx.Client(base_url=API_BASE_URL, headers=API_HEADERS, timeout=120.0) as client:
        resp = client.post(
            f"/api/v1/assets/{asset_code}/retrain-from-db",
            params={"mode": mode},
        )
        resp.raise_for_status()
        return resp.json()


# Sidebar: Language selector, API health & asset selection
with st.sidebar:
    lang_choice = st.radio(
        "Language / Idioma",
        options=["EN", "ES"],
        format_func=lambda x: "English" if x == "EN" else "Español",
        horizontal=True,
    )
    t = TEXTS[lang_choice]

    st.header(t["system_status"])
    try:
        health = api_get("/api/v1/health")
        st.success(f"{t['api_connected']} (v{health['version']})")
        assets = api_get("/api/v1/assets")
    except Exception as exc:
        st.error(f"{t['api_error']} `{API_BASE_URL}`.\n\nError: {exc}")
        st.stop()

    if not assets:
        st.warning(t["no_assets"])
        st.stop()

    asset_map = {a["code"]: a for a in assets}
    selected_code = st.selectbox(t["monitored_asset"], options=list(asset_map.keys()))
    asset_info = asset_map[selected_code]

    st.markdown(f"**{t['type']}:** {asset_info['equipment_type']}")
    st.markdown(f"**{t['sensors']}:** `{', '.join(asset_info['sensors'])}`")
    st.markdown(f"**{t['active_model']}:** `{asset_info['active_model_version'] or t['untrained']}`")

st.title("Sentinel-ML")
st.caption(t["subtitle"])

tab_train, tab_monitor, tab_explain, tab_alerts, tab_drift, tab_builder = st.tabs(
    [t["tab_train"], t["tab_monitor"], t["tab_explain"], t["tab_alerts"], t["tab_drift"], t["tab_builder"]]
)

# --- TAB 1: CONFIGURATION & TRAINING ---
with tab_train:
    st.subheader(f"{t['train_header']} {selected_code}")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        mode = st.radio(
            t["algo_mode"],
            options=["isolation_forest", "random_forest"],
            index=0 if asset_info["model_mode"] == "isolation_forest" else 1,
            horizontal=True,
            help=t["algo_help"],
        )
        uploaded_csv = st.file_uploader(t["upload_csv"], type=["csv"])

        sample_prefix_map = {
            "PUMP-01": "pump_01",
            "COLDROOM-01": "coldroom_01",
            "SERVER-01": "server_01",
        }
        prefix = sample_prefix_map.get(selected_code, selected_code.lower().replace("-", "_"))
        sample_path = (
            Path(f"data/synthetic/{prefix}_train.csv")
            if mode == "isolation_forest"
            else Path(f"data/synthetic/{prefix}_labeled.csv")
        )
        use_sample = st.checkbox(
            f"{t['use_sample']} (`{sample_path.name}`)",
            value=uploaded_csv is None and sample_path.exists(),
        )

        btn_col1, btn_col2 = st.columns(2)
        if btn_col1.button(t["train_btn"], type="primary"):
            try:
                if uploaded_csv is not None:
                    fname, fbytes = uploaded_csv.name, uploaded_csv.getvalue()
                elif use_sample and sample_path.exists():
                    fname, fbytes = sample_path.name, sample_path.read_bytes()
                else:
                    st.warning(t["warn_upload"])
                    st.stop()

                with st.spinner(t["training_spinner"]):
                    result = api_train(selected_code, mode, fname, fbytes)
                st.success(f"`{result['version']}` {t['train_success']}")
                st.json(result)
            except Exception as exc:
                st.error(f"{t['train_fail']}: {exc}")

        if btn_col2.button(t["retrain_db_btn"]):
            try:
                with st.spinner(t["retrain_db_spinner"]):
                    result = api_retrain_from_db(selected_code, mode)
                st.success(f"`{result['version']}` {t['train_success']}")
                st.json(result)
            except Exception as exc:
                st.error(f"{t['train_fail']}: {exc}")

    with col_right:
        st.markdown(f"#### {t['registry_header']}")
        try:
            models = api_get("/api/v1/models", params={"asset_code": selected_code})
            if models:
                mdf = pd.DataFrame(
                    [
                        {
                            "Version": m["version"],
                            "Algorithm": m["algorithm"],
                            "Active": m["is_active"],
                            "Trained": m["trained_at"][:19],
                        }
                        for m in models
                    ]
                )
                st.dataframe(mdf, use_container_width=True, hide_index=True)
            else:
                st.info(t["no_models"])
        except Exception as exc:
            st.error(f"Error: {exc}")

# --- TAB 2: TIME-SERIES MONITORING & LIVE PREDICT ---
with tab_monitor:
    st.subheader(f"{t['monitor_header']} — {selected_code}")

    # Executive Asset Health Gauge + Time-to-Threshold
    try:
        hi = api_get(f"/api/v1/assets/{selected_code}/health-index", params={"window_hours": 6})
        gcol1, gcol2 = st.columns([1, 2])
        score = hi["health_score"]
        bar_color = "#10B981" if score >= 80 else ("#F59E0B" if score >= 55 else ("#F97316" if score >= 30 else "#EF4444"))
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                title={"text": f"{t['health_index_title']}<br><span style='font-size:0.8em'>{hi['status']}</span>"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": bar_color},
                    "steps": [
                        {"range": [0, 30], "color": "#FEE2E2"},
                        {"range": [30, 55], "color": "#FFEDD5"},
                        {"range": [55, 80], "color": "#FEF3C7"},
                        {"range": [80, 100], "color": "#D1FAE5"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=230, margin={"l": 20, "r": 20, "t": 45, "b": 10})
        gcol1.plotly_chart(fig_gauge, use_container_width=True)

        with gcol2:
            st.markdown(f"#### {t['ttt_title']}")
            ttt_df = pd.DataFrame(hi["time_to_threshold"])
            if not ttt_df.empty:
                st.dataframe(
                    ttt_df[["sensor", "current_value", "unit", "slope_per_hour", "r_squared", "hours_to_critical", "status"]],
                    use_container_width=True,
                    hide_index=True,
                )
    except Exception:
        pass

    readings = api_get(f"/api/v1/assets/{selected_code}/readings", params={"limit": 400})
    alerts = api_get("/api/v1/alerts", params={"asset_code": selected_code, "limit": 200})

    rdf = pd.DataFrame(readings) if readings else pd.DataFrame()
    if not rdf.empty:
        rdf["timestamp"] = pd.to_datetime(rdf["timestamp"])
        alert_ts = {a["timestamp"] for a in alerts}

        for sensor in asset_info["sensors"]:
            if sensor not in rdf.columns:
                continue
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=rdf["timestamp"],
                    y=rdf[sensor],
                    mode="lines",
                    name=sensor,
                    line={"width": 1.8},
                )
            )
            if alert_ts:
                adf = rdf[rdf["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00").isin(alert_ts)]
                if not adf.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=adf["timestamp"],
                            y=adf[sensor],
                            mode="markers",
                            name="Alert",
                            marker={"color": "crimson", "size": 8, "symbol": "x"},
                        )
                    )
            fig.update_layout(
                title=f"Sensor: {sensor}",
                height=260,
                margin={"l": 20, "r": 20, "t": 35, "b": 20},
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(t["no_telemetry"])

    st.divider()
    st.markdown(f"#### {t['live_sim_header']}")
    with st.form("live_predict_form"):
        cols = st.columns(len(asset_info["sensors"]))
        sensor_inputs: dict[str, float] = {}
        for idx, sensor in enumerate(asset_info["sensors"]):
            default_val = (
                float(rdf[sensor].dropna().iloc[-1])
                if not rdf.empty and sensor in rdf.columns and rdf[sensor].notna().any()
                else 0.0
            )
            sensor_inputs[sensor] = cols[idx].number_input(sensor, value=round(default_val, 3), step=0.1)
        submitted = st.form_submit_button(t["eval_btn"])
        if submitted:
            payload = {
                "asset_code": selected_code,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "readings": sensor_inputs,
                "persist": True,
            }
            try:
                pred = api_post_json("/api/v1/predict", payload)
                if pred["is_anomaly"]:
                    st.error(f"[{pred['status']} / {pred['alert_type']} / {pred['severity']}] {pred['message']}")
                else:
                    st.success(f"[{pred['status']}] Score: {pred['anomaly_score']} — {pred['message']}")
                st.json(pred)
            except Exception as exc:
                st.error(f"{t['predict_fail']}: {exc}")

# --- TAB 3: SHAP EXPLAINABILITY ---
with tab_explain:
    st.subheader(t["explain_header"])
    alerts_all = api_get("/api/v1/alerts", params={"asset_code": selected_code, "limit": 50})
    if not alerts_all:
        st.info(t["no_alerts_asset"])
    else:
        options = {
            f"#{a['id']} | {a['timestamp'][:19]} | {a['alert_type']} | {a['severity']} (score={a['anomaly_score']:.2f})": a
            for a in alerts_all
        }
        chosen_label = st.selectbox(t["select_alert"], options=list(options.keys()))
        chosen = options[chosen_label]
        st.markdown(f"**{t['message_label']}:** {chosen['message']}")

        causes = chosen.get("root_causes", [])
        if causes:
            cdf = pd.DataFrame(causes)
            fig_bar = px.bar(
                cdf,
                x="contribution_pct",
                y="sensor",
                orientation="h",
                text="contribution_pct",
                title=t["contrib_title"],
                labels={"contribution_pct": t["contrib_axis"], "sensor": "Sensor"},
            )
            fig_bar.update_layout(height=300, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_bar, use_container_width=True)
            st.dataframe(cdf, use_container_width=True, hide_index=True)

# --- TAB 4: ALERT LOG & HUMAN-IN-THE-LOOP FEEDBACK ---
with tab_alerts:
    st.subheader(t["alerts_header"])
    fcol1, fcol2 = st.columns(2)
    sev_filter = fcol1.selectbox(t["filter_sev"], ["ALL", "HIGH", "MEDIUM", "LOW"])
    type_filter = fcol2.selectbox(t["filter_type"], ["ALL", "ML_ANOMALY", "THRESHOLD", "SENSOR_HEALTH"])

    params = {"asset_code": selected_code, "limit": 200}
    if sev_filter != "ALL":
        params["severity"] = sev_filter
    if type_filter != "ALL":
        params["alert_type"] = type_filter

    filtered_alerts = api_get("/api/v1/alerts", params=params)
    if filtered_alerts:
        flat_rows = [
            {
                "id": a["id"],
                "timestamp": a["timestamp"],
                "alert_type": a["alert_type"],
                "severity": a["severity"],
                "anomaly_score": a["anomaly_score"],
                "reviewed": a["reviewed"],
                "operator_feedback": a["operator_feedback"],
                "message": a["message"],
            }
            for a in filtered_alerts
        ]
        adf = pd.DataFrame(flat_rows)
        st.dataframe(adf, use_container_width=True, hide_index=True)

        st.download_button(
            label=t["export_csv"],
            data=adf.to_csv(index=False).encode("utf-8"),
            file_name=f"sentinel_alerts_{selected_code}.csv",
            mime="text/csv",
        )

        st.markdown(f"#### {t['review_header']}")
        rcol1, rcol2, rcol3 = st.columns([1, 2, 1])
        target_id = rcol1.selectbox(t["alert_id"], options=[a["id"] for a in filtered_alerts])
        feedback = rcol2.selectbox(t["verdict"], options=["CONFIRMED_FAULT", "FALSE_ALARM", "PENDING"])
        if rcol3.button(t["save_review"]):
            try:
                updated = api_patch_json(
                    f"/api/v1/alerts/{target_id}/review",
                    {"reviewed": True, "operator_feedback": feedback},
                )
                st.success(f"#{updated['id']} {t['review_saved']} {updated['operator_feedback']}.")
                st.rerun()
            except Exception as exc:
                st.error(f"{t['review_fail']}: {exc}")
    else:
        st.info(t["no_alerts_filter"])

# --- TAB 5: DATA DRIFT MONITOR ---
with tab_drift:
    st.subheader(f"{t['drift_header']} — {selected_code}")
    win_hours = st.select_slider(t["drift_window"], options=[6, 12, 24, 48, 72, 168], value=24)
    try:
        drift = api_get(f"/api/v1/assets/{selected_code}/drift", params={"window_hours": win_hours})
        status = drift["overall_status"]
        if status == "SEVERE_DRIFT":
            st.error(f"[{status}] {t['drift_retrain_warn']} (Model: `{drift['model_version']}`, Samples: {drift['total_running_samples']})")
        elif status == "MODERATE_DRIFT":
            st.warning(f"[{status}] {t['drift_moderate_info']} (Model: `{drift['model_version']}`, Samples: {drift['total_running_samples']})")
        else:
            st.success(f"[{status}] {t['drift_stable_ok']} (Model: `{drift['model_version']}`, Samples: {drift['total_running_samples']})")

        ddf = pd.DataFrame(drift["sensors"])
        if not ddf.empty:
            fig_psi = px.bar(
                ddf,
                x="sensor",
                y="psi",
                color="status",
                text="psi",
                title=t["psi_chart_title"],
                color_discrete_map={
                    "STABLE": "#10B981",
                    "MODERATE_DRIFT": "#F59E0B",
                    "SEVERE_DRIFT": "#EF4444",
                },
            )
            fig_psi.add_hline(y=0.10, line_dash="dash", line_color="orange", annotation_text="Moderate (0.10)")
            fig_psi.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="Severe (0.25)")
            fig_psi.update_layout(height=320)
            st.plotly_chart(fig_psi, use_container_width=True)
            st.dataframe(ddf, use_container_width=True, hide_index=True)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            st.info(t["drift_no_model"])
        else:
            st.error(f"Drift check error: {exc.response.text}")
    except Exception as exc:
        st.error(f"Drift check failed: {exc}")

# --- TAB 6: NO-CODE ASSET BUILDER & EXECUTIVE REPORT ---
with tab_builder:
    st.subheader(f"{t['report_header']} — {selected_code}")
    rep_win = st.select_slider("Window (hours)", options=[6, 12, 24, 48, 72, 168], value=24, key="rep_win")
    try:
        report_html = api_get_text(
            f"/api/v1/assets/{selected_code}/report",
            params={"window_hours": rep_win, "lang": lang_choice.lower()},
        )
        st.download_button(
            label=t["report_btn"],
            data=report_html.encode("utf-8"),
            file_name=f"sentinel_report_{selected_code}_{lang_choice.lower()}.html",
            mime="text/html",
            type="primary",
        )
    except Exception as exc:
        st.error(f"Report generation error: {exc}")

    st.divider()
    st.subheader(t["builder_header"])
    bcol1, bcol2, bcol3 = st.columns(3)
    new_code = bcol1.text_input(t["builder_code"], value="MOTOR-01")
    new_type = bcol2.text_input(t["builder_type"], value="Electric Induction Motor")
    new_interval = bcol3.number_input(t["builder_interval"], min_value=5, max_value=3600, value=60)
    new_desc = st.text_input(t["builder_desc"], value="Monitored industrial motor created via Sentinel-ML UI.")

    st.caption(t["builder_sensors_hint"])
    default_sensors = pd.DataFrame(
        [
            {"name": "temperature", "unit": "C", "min_physical": 0.0, "max_physical": 140.0, "warn_high": 85.0, "crit_high": 100.0},
            {"name": "current", "unit": "A", "min_physical": 0.0, "max_physical": 100.0, "warn_high": 45.0, "crit_high": 55.0},
        ]
    )
    edited_sensors = st.data_editor(default_sensors, num_rows="dynamic", use_container_width=True)

    if st.button(t["builder_create_btn"]):
        sensors_payload = []
        for _, row in edited_sensors.dropna(subset=["name", "unit"]).iterrows():
            th = {}
            if pd.notna(row.get("warn_high")):
                th["warn_high"] = float(row["warn_high"])
            if pd.notna(row.get("crit_high")):
                th["crit_high"] = float(row["crit_high"])
            sensors_payload.append(
                {
                    "name": str(row["name"]).strip(),
                    "unit": str(row["unit"]).strip(),
                    "physical_range": [float(row["min_physical"]), float(row["max_physical"])],
                    "flatline_max_repeats": 12,
                    "hard_thresholds": th,
                }
            )

        payload = {
            "asset": {
                "code": new_code.strip(),
                "equipment_type": new_type.strip(),
                "description": new_desc.strip(),
            },
            "sampling": {
                "expected_interval_seconds": int(new_interval),
                "max_gap_minutes": 30,
                "startup_grace_minutes": 5,
            },
            "sensors": sensors_payload,
        }
        try:
            created = api_post_json("/api/v1/assets", payload)
            st.success(f"`{created['code']}` {t['builder_created']}")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not create asset: {exc}")
