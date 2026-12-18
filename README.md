<div align="center">

# 📡 Sentinel-ML

### Open-Source, YAML-Configurable Time-Series Monitoring & Explainable Predictive Anomaly Detection
*Plataforma Open-Source Configurable por YAML para Monitoreo de Series de Tiempo y Detección Predictiva Explicable de Anomalías*

[![CI](https://github.com/FARGOZ/Sentinel-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/FARGOZ/Sentinel-ML/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0EA5E9.svg?style=for-the-badge)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[🇬🇧 English](#-english) • [🇪🇸 Español](#-español) • [🏗️ Architecture](#️-architecture) • [⚡ Quickstart](#-quickstart-3-steps) • [🔌 API Reference](#-api-reference) • [👨‍💻 Authors](#-authors--credits)

</div>

---

## 🇬🇧 English

### Why Sentinel-ML?

Most open-source anomaly detection projects fall into two extremes: academic libraries that require heavy engineering to deploy, or isolated Jupyter Notebooks that never leave a laptop. **Sentinel-ML** bridges that gap as a **white-label, plug-and-play platform** designed for engineers, makers, students, and industrial/IoT enthusiasts.

Configure your asset in a clean **YAML file**, feed historical CSV or live JSON sensor telemetry, and get **early multivariate anomaly alerts with real SHAP explanations**—without writing custom ML code.

> **Scope & Physics Note:** Sentinel-ML is engineered for **low-frequency process telemetry and pre-aggregated metrics** (temperature, discharge pressure, RMS vibration in `mm/s`, current, humidity, CPU load/RPM sampled every few seconds to minutes). It is not intended for raw kHz accelerometer waveforms or FFT spectral analysis.

---

### ✨ Key Capabilities

| Pillar | What Sentinel-ML Delivers |
| :--- | :--- |
| **🛡️ 2-Layer Detection** | **Layer 1 (Deterministic):** Catches missing/NaN readings, out-of-physical-range faults (broken 4–20 mA loops / open thermocouples), frozen sensors (*flatline*), and hard safety thresholds (`warn`/`crit`) before ML runs.<br>**Layer 2 (Multivariate ML):** Detects subtle cross-sensor drift hours before hard thresholds trip. |
| **⚙️ Operating State Awareness** | Declarative `running_condition` and `startup_grace_minutes` prevent false alarms during planned shutdowns (`IDLE`) and startup transients (`STARTUP_GRACE`). |
| **⏱️ Time-Based Feature Engine** | Shared identically by offline training and online inference (zero *training-serving skew*): short & long time windows, physical hourly drift slopes, automatic segmentation on communication gaps (`max_gap_minutes`), and explicit `WARMING_UP` cold-start handling. |
| **🧠 Dual ML Engine** | **Isolation Forest** (unsupervised, calibrated via empirical percentiles to `[0.0, 1.0]`) when no fault labels exist, or **Random Forest** (supervised with strict chronological 80/20 split—zero data leakage). |
| **🔍 True Explainability (SHAP)** | Uses `shap.TreeExplainer` aggregated at the sensor level alongside robust Median/MAD Z-scores so operators see the exact contribution (%) of each physical variable. |
| **🔁 Lightweight MLOps & Human-in-the-Loop** | SQLite (`WAL` mode) or PostgreSQL persistence via SQLAlchemy, SHA-256 YAML schema-hash drift guards, versioned `.joblib` + `.json` artifacts, operator alert verdicts (`CONFIRMED_FAULT` / `FALSE_ALARM`), and 1-click **`retrain-from-db`**. |
| **🌐 Bilingual Dashboard (EN / ES)** | Decoupled Streamlit web UI (pure HTTP client of FastAPI) with live **English / Español** switching, interactive Plotly charts, SHAP root-cause bar charts, live inference simulator, and CSV alert export. |

---

### 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Input["1. Telemetry & Config"]
        YAML["Asset YAML (configs/assets/*.yaml)"]
        CSV["Historical CSV / Live JSON"]
    end

    subgraph Layer1["2. Layer 1: Deterministic & Physics"]
        HEALTH["Sensor Health (Missing / OOR / Flatline)"]
        STATE["Operating State (IDLE / STARTUP_GRACE)"]
        THRESH["Hard Safety Thresholds (Warn / Crit)"]
    end

    subgraph Layer2["3. Layer 2: Multivariate ML & SHAP"]
        FEATS["Time-Based Rolling Features (Gap-Aware)"]
        MODEL["Dual ML Pipeline (Isolation Forest / Random Forest)"]
        SHAP["SHAP TreeExplainer + Calibrated Score"]
    end

    subgraph MLOps["4. Persistence & Consumption"]
        SQL["SQLite WAL / PostgreSQL + .joblib Registry"]
        API["FastAPI REST API (:8000)"]
        UI["Streamlit Dashboard EN/ES (:8501)"]
    end

    YAML --> Layer1
    YAML --> Layer2
    CSV --> API
    API --> HEALTH --> STATE --> THRESH --> FEATS --> MODEL --> SHAP
    SHAP --> SQL
    SQL --> API
    API <-->|"HTTP / JSON"| UI
```

---

### ⚡ Quickstart (3 Steps)

#### Option A — Local Python (`3.11+`)

```bash
# 1. Clone, create virtual environment & install dependencies
git clone https://github.com/FARGOZ/Sentinel-ML.git
cd Sentinel-ML
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate realistic synthetic telemetry for all 3 bundled assets
python scripts/seed_sensors.py

# 3. Launch API (Terminal 1) and Bilingual Dashboard (Terminal 2)
uvicorn src.api.main:app --reload --port 8000
streamlit run src/ui/app.py --server.port 8501
```

#### Option B — Docker Compose (2 Decoupled Containers + Optional PostgreSQL)

```bash
# Default Plug & Play (SQLite WAL)
docker compose up --build

# Production profile with PostgreSQL 16
DATABASE_URL=postgresql://sentinel:sentinel@postgres:5432/sentinel docker compose --profile postgres up --build
```

* **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
* **Interactive Dashboard (EN / ES):** `http://localhost:8501`

---

### 🧩 Included Plug & Play Asset Templates (`configs/assets/`)

| Asset Code | Template File | Monitored Sensors | Simulated Failure Modes |
| :--- | :--- | :--- | :--- |
| **`PUMP-01`** | `pump_industrial.yaml` | `temperature`, `vibration_rms`, `pressure` | Bearing/seal drift, cavitation, shutdowns, flatline, open thermocouple |
| **`COLDROOM-01`** | `cold_room.yaml` | `temperature`, `humidity`, `compressor_current` | Defrost cycles, door ajar, slow refrigerant leak, sensor faults |
| **`SERVER-01`** | `homelab_server.yaml` | `cpu_temp`, `cpu_load`, `fan_rpm` | Reboot cycles, fan degradation, airflow blockage, thermal spike |

<details>
<summary><b>📄 Example YAML Configuration (<code>configs/assets/pump_industrial.yaml</code>)</b></summary>

```yaml
asset:
  code: "PUMP-01"
  equipment_type: "Centrifugal Water Pump"

sampling:
  expected_interval_seconds: 300
  max_gap_minutes: 30
  startup_grace_minutes: 15

operating_state:
  running_condition:
    sensor: "pressure"
    operator: ">"
    value: 0.5

sensors:
  - name: "temperature"
    unit: "C"
    physical_range: [0.0, 130.0]
    flatline_max_repeats: 12
    hard_thresholds: { warn_high: 80.0, crit_high: 95.0 }
  - name: "vibration_rms"
    unit: "mm/s"
    physical_range: [0.0, 25.0]
    flatline_max_repeats: 12
    hard_thresholds: { warn_high: 4.5, crit_high: 7.1 }
  - name: "pressure"
    unit: "bar"
    physical_range: [0.0, 15.0]
    flatline_max_repeats: 12
    hard_thresholds: { warn_low: 3.0, crit_low: 2.0, crit_high: 10.0 }

features:
  short_window_minutes: 60
  long_window_minutes: 360
  min_samples_in_window: 6

model:
  mode: "isolation_forest"
  contamination: 0.02
  n_estimators: 200
  severity_percentiles: { low: 95.0, medium: 98.0, high: 99.5 }
```

</details>

---

### 🔌 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | API status, DB connectivity, configured assets, active models |
| `GET` | `/metrics` | Prometheus 0.0.4 metrics for Grafana scraping (latency, alerts, DB gauges) |
| `GET` | `/api/v1/assets` | List all YAML-configured assets and active model versions |
| `POST` | `/api/v1/assets` | Validate & save a new asset YAML configuration (No-Code Asset Builder) |
| `GET` | `/api/v1/assets/{code}/readings` | Fetch recent wide-format telemetry for plotting |
| `POST` | `/api/v1/train` | Upload historical CSV and train/promote `isolation_forest` or `random_forest` |
| `POST` | `/api/v1/assets/{code}/retrain-from-db` | Retrain directly from stored SQL telemetry + operator feedback |
| `POST` | `/api/v1/predict` | Single-reading online inference (Layer 1 + Layer 2 + SHAP) |
| `POST` | `/api/v1/predict/batch` | Chronological batch inference |
| `GET` | `/api/v1/alerts` | Query alert log by asset, severity, alert type, or review state |
| `PATCH` | `/api/v1/alerts/{id}/review` | Submit operator verdict (`CONFIRMED_FAULT` / `FALSE_ALARM`) |
| `GET` | `/api/v1/models` | Inspect versioned model registry and evaluation metrics |
| `GET` | `/api/v1/assets/{code}/drift` | Compute per-sensor PSI & KS-test data drift vs. training baseline |
| `GET` | `/api/v1/assets/{code}/health-index` | Executive 0–100% Asset Health Index + Time-to-Threshold (RUL proxy) |
| `GET` | `/api/v1/assets/{code}/report` | Download print-ready bilingual (EN/ES) HTML Executive Shift Report |
| `POST` | `/api/v1/assets/{code}/test-webhook` | Send a test alert to the configured Discord/Slack/Telegram/generic webhook |

<details>
<summary><b>🧪 Example Online Inference Contract (<code>POST /api/v1/predict</code>)</b></summary>

```json
// Request
{
  "asset_code": "PUMP-01",
  "timestamp": "2026-12-17T11:30:00Z",
  "readings": { "temperature": 58.4, "vibration_rms": 3.39, "pressure": 4.59 }
}

// Response (Early multivariate drift caught BEFORE any hard threshold!)
{
  "asset_code": "PUMP-01",
  "status": "ALERT",
  "model_version": "IF-20261217110000",
  "is_anomaly": true,
  "alert_type": "ML_ANOMALY",
  "anomaly_score": 0.7862,
  "severity": "MEDIUM",
  "message": "Multivariate anomaly detected (MEDIUM, score=0.79). Primary SHAP driver: vibration_rms (55.1%).",
  "root_causes": [
    { "sensor": "vibration_rms", "value": 3.39, "shap_value": 3.6386, "robust_z_score": 10.01, "contribution_pct": 55.06 },
    { "sensor": "pressure",      "value": 4.59, "shap_value": 2.1601, "robust_z_score": -2.18, "contribution_pct": 33.76 },
    { "sensor": "temperature",   "value": 58.4, "shap_value": 0.5816, "robust_z_score":  1.49, "contribution_pct": 11.18 }
  ]
}
```

</details>

---

### 📂 Repository Structure & Testing

```text
Sentinel-ML/
├── configs/assets/          # Multi-asset YAML definitions (pump, cold room, server)
├── data/                    # Synthetic & uploaded telemetry folders (gitignored CSVs)
├── models/                  # Versioned .joblib artifacts & metadata JSON (gitignored)
├── scripts/
│   ├── seed_sensors.py      # Multi-asset realistic telemetry simulator
│   ├── stream_simulator.py  # Real-time IoT HTTP streaming simulator CLI
│   └── mqtt_bridge.py       # Optional MQTT-to-API bridge (ESP32 / Home Assistant / PLC)
├── src/
│   ├── core/                # Pydantic v2 YAML config loader + SQLAlchemy (SQLite WAL / PostgreSQL)
│   ├── models/              # ORM tables & API Pydantic schemas
│   ├── ml/                  # Layer 1 preprocess, time-based features, dual trainer, SHAP predictor
│   ├── api/                 # FastAPI REST application
│   └── ui/                  # Bilingual EN/ES Streamlit dashboard (pure HTTP client)
├── tests/                   # Automated pytest unit & API integration suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

Run the full automated test suite:

```bash
pytest -v
```

#### Optional: MQTT Bridge & API Key Protection

```bash
# Protect API endpoints in production (optional; disabled by default locally)
export API_KEY="your-secret-key"

# Bridge any MQTT broker (ESP32, Raspberry Pi, Home Assistant) -> POST /api/v1/predict
pip install paho-mqtt
python scripts/mqtt_bridge.py --broker localhost --topic "sentinel/+/telemetry"
```

---

## 🇪🇸 Español

### ¿Qué es Sentinel-ML?

**Sentinel-ML** es una plataforma **open-source, ligera y sin ataduras de marca (*white-label*)** para monitorear maquinaria industrial, cuartos fríos, servidores o prototipos IoT y detectar anomalías de forma temprana y explicable **sin programar modelos desde cero**.

Basta con definir tus sensores en un archivo **YAML**, cargar un histórico CSV o enviar lecturas JSON en vivo, y el sistema entrega **alertas tempranas multivariadas explicadas con SHAP**.

> **Nota técnica de alcance:** Sentinel-ML está diseñado para **telemetría de proceso y métricas agregadas de baja frecuencia** (temperatura, presión, vibración RMS en `mm/s`, corriente, humedad, carga de CPU/RPM muestreadas cada segundos o minutos). No está pensado para formas de onda crudas de acelerómetros en kHz ni análisis FFT.

### Capacidades Clave

* **Detección en 2 Capas:**
  * **Capa 1 (Determinista y Salud de Sensor):** Detecta lecturas faltantes, valores fuera de rango físico (cable roto / termopar abierto), sensores congelados (*flatline*) y umbrales duros de seguridad (`warn`/`crit`) de forma independiente al ML.
  * **Gestión de Estados Operativos:** `running_condition` y `startup_grace_minutes` evitan falsas alarmas durante paradas planificadas (`IDLE`) y transitorios de arranque (`STARTUP_GRACE`).
  * **Capa 2 (ML Multivariado):** Variables temporales por ventana de tiempo (corta/larga, pendiente física por hora y segmentación automática ante cortes de comunicación) alimentando **Isolation Forest** (no supervisado con calibración por percentiles) o **Random Forest** (supervisado con división temporal estricta sin fuga de datos).
* **Explicabilidad Real con SHAP (`TreeExplainer`):** Calcula la contribución porcentual exacta de cada sensor junto con Z-score robusto (Mediana/MAD).
* **MLOps Ligero y *Human-in-the-Loop*:** Persistencia SQL (SQLite en modo `WAL` o PostgreSQL), validación de esquema YAML por hash SHA-256, versionado `.joblib` + `.json`, revisión de alertas (`CONFIRMED_FAULT` / `FALSE_ALARM`) y reentrenamiento en 1 clic desde base de datos (`POST /api/v1/assets/{code}/retrain-from-db`).
* **Interfaz Web Bilingüe (EN / ES):** Tablero interactivo en Streamlit (cliente HTTP puro de FastAPI) con cambio instantáneo entre **Inglés y Español**, gráficos Plotly, explicabilidad SHAP, simulador en vivo y exportación CSV.

### Inicio Rápido (3 Pasos)

```bash
# 1. Clonar repositorio, crear entorno virtual e instalar dependencias
git clone https://github.com/FARGOZ/Sentinel-ML.git
cd Sentinel-ML
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Generar datasets sintéticos realistas para los 3 activos incluidos
python scripts/seed_sensors.py

# 3. Iniciar API (Terminal 1) y Tablero Web Bilingüe (Terminal 2)
uvicorn src.api.main:app --reload --port 8000
streamlit run src/ui/app.py --server.port 8501
```

Con Docker Compose: `docker compose up --build`.

---

## 👨‍💻 Authors & Credits

| Author / Autor | Role / Rol | GitHub |
| :--- | :--- | :--- |
| **Farley Giovanni Gonzalez Londoño** | Creator, Technical Lead & Architecture / Creador, Líder Técnico y Arquitectura | [@FARGOZ](https://github.com/FARGOZ) |

### Contributing / Contribuciones

Contributions, new asset YAML templates, bug reports, and ideas from the open-source community are welcome! Feel free to open an Issue or submit a Pull Request.

### License / Licencia

Distributed under the **MIT License**. See [LICENSE](LICENSE) for full details.
