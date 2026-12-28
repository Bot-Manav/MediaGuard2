# MediaGuard2

> **Archived / Superseded Prototype:** This repository is an intermediate snapshot of the MediaGuard project kept only for historical reference and is **recommended for archiving**. For the later, fuller repository, visit **[Bot-Manav/MediaGuard3](https://github.com/Bot-Manav/MediaGuard3)**.
>
> There is **no active live deployment** for this repository. The previous Azure App Service deployment workflow was removed in commit `7071f8e` (2026-01-08).

A minimal Streamlit prototype that sends uploaded images and/or text to **Azure Content Safety** and displays normalized risk scores and category severities.

---

## Problem Statement

Reviewing user-submitted images and text manually for unsafe content is slow and inconsistent. This intermediate prototype explored wiring a lightweight Python web UI (`Streamlit`) directly to the Azure Content Safety REST API to return structured moderation categories and a simple risk classification.

---

## What It Actually Does

Everything currently in this repository consists of three Python files, a dependency list, and a regression test module:

- **`app.py`** (Streamlit UI):
  - Checks whether `AZURE_CONTENT_SAFETY_ENDPOINT` and `AZURE_CONTENT_SAFETY_KEY` are set (`_env_status()`) and shows a warning banner if either is missing.
  - Accepts an optional uploaded image (`png`, `jpg`, `jpeg`, `bmp`, `webp`) and/or optional text input.
  - Runs `AIAnalysisEngine.analyze(...)` when **Analyze** is clicked.
  - Displays the overall `classification`, `risk_percentage`, per-modality category severity JSON, and the raw result dictionary (`st.json(result)`).
  - Shows sanitized error messages if analysis fails or raises an unexpected exception (no stack traces rendered in the UI).
- **`modules/ai_analysis.py`** (`AIAnalysisEngine`):
  - Calls Azure Content Safety REST API (`api-version=2023-10-01`) with a 30-second timeout:
    - Image moderation: `POST {endpoint}/contentsafety/image:analyze?api-version=2023-10-01` (base64-encoded image bytes).
    - Text moderation: `POST {endpoint}/contentsafety/text:analyze?api-version=2023-10-01` (JSON text payload).
  - Accepts `bytes`/`bytearray`, file-like objects with `.read()`, or existing local file paths for image input.
  - Reads `categoriesAnalysis` entries, normalizes the maximum severity (`0–4`) to risk (`0.0–1.0` via `max_severity / 4.0`), and classifies risk as:
    - `>= 0.7` -> `unsafe`
    - `>= 0.4` -> `sensitive`
    - `< 0.4` -> `safe`
  - Logs exceptions server-side with `logging.exception(...)` and returns sanitized user-facing error strings.
- **`modules/utils.py`**:
  - Defines `image_to_bytes()` (converts `bytes`, file-like objects, or `PIL.Image.Image` to raw bytes) and `require_env()` (raises `EnvironmentError` if an environment variable is unset).
  - **Note:** Neither helper is currently imported or called by `app.py` or `modules/ai_analysis.py`.
- **`tests/test_error_sanitization.py`**:
  - Unit/regression tests for error sanitization (`SEC-35`), mocking `requests` so they run without external dependencies or Azure credentials.

This snapshot contains **no** local ML models, deepfake detection, fake-news analysis, or database/blockchain layers.

---

## Screenshots

No screenshots are included in this repository. The Streamlit UI could not be rendered on the verification host because `streamlit` and `requests` were not installed and no Azure Content Safety credentials were configured.

---

## Tech Stack

Verified from source code and `requirements.txt`:

- **Language:** Python
- **UI:** Streamlit (`streamlit>=1.31.0`)
- **HTTP Client:** Requests (`requests>=2.31.0`)
- **External API:** Azure Content Safety REST API (`2023-10-01`)
- **Image Library (in `modules/utils.py`):** Pillow (`Pillow>=10.0.0`)
- **Listed but unused in code:** `python-dotenv>=1.0.0`
- **Testing:** `pytest` (standard library `ast`, `importlib`, `unittest.mock` used in `tests/test_error_sanitization.py`)

---

## Setup & Local Usage

### Environment Variables

The app reads credentials strictly from environment variables (no hardcoded defaults or secrets):

| Variable | Required | Purpose |
| --- | --- | --- |
| `AZURE_CONTENT_SAFETY_ENDPOINT` | Yes | Base URL of your Azure Content Safety resource |
| `AZURE_CONTENT_SAFETY_KEY` | Yes | Subscription key sent in `Ocp-Apim-Subscription-Key` |

Because `python-dotenv` is **not** called in `app.py` or `modules/ai_analysis.py`, export these variables directly in your shell rather than relying on a `.env` file being auto-loaded.

### Install & Run (Not live-tested on verification host)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt

# PowerShell example:
$env:AZURE_CONTENT_SAFETY_ENDPOINT = "https://<your-resource>.cognitiveservices.azure.com"
$env:AZURE_CONTENT_SAFETY_KEY = "<your-key>"

streamlit run app.py
```

*(Untested step: `streamlit run app.py` and live requests to Azure Content Safety were not executed during verification because `streamlit`, `requests`, `python-dotenv`, and Azure credentials were not installed/configured on the verification host.)*

---

## Verified Checks

Checks actually executed on the verification host (Python 3.15.2, Windows):

```powershell
python -m py_compile app.py modules/ai_analysis.py modules/utils.py
# Exit code: 0

python -m pytest tests/test_error_sanitization.py -v
# 5 passed in 0.31s (Exit code: 0)
```

Passing tests in `tests/test_error_sanitization.py`:
- `test_app_does_not_render_tracebacks`
- `test_text_request_error_is_sanitized`
- `test_image_request_error_is_sanitized`
- `test_image_read_error_is_sanitized`
- `test_fatal_analysis_error_is_sanitized`

Not installed on the verification host: `streamlit`, `requests`, `python-dotenv`. (`Pillow` was installed.)

---

## Security Notes

### Phase 2 Hardening (`SEC-35`, uncommitted on `cleanup/recruiter-ready`)

- Removed `traceback` import and `st.text(traceback.format_exc())` output from `app.py`; unexpected errors now log via `logger.exception(...)` and display a generic message in Streamlit.
- Sanitized error strings returned by `modules/ai_analysis.py` for fatal analysis errors, image read failures, and `requests.RequestException` failures so internal endpoint URLs, local file paths, and raw exception details are not exposed to users.
- Added fallback error messages in `app.py` when rendering `analysis_failed` responses.
- Added `.gitignore` covering Python caches, virtual environments, `.env*` files, private keys, logs, ML artifacts, local databases, and OS/IDE files.
- Added `tests/test_error_sanitization.py` to verify tracebacks and raw exception strings are not surfaced.

### Retired CI/CD Workflow Advisory

Commit `7071f8e` (2026-01-08) removed `.github/workflows/main_mediaguard-app-sea.yml`. Redacted inspection of git history confirmed that the deleted workflow contained no hardcoded credentials — only `${{ secrets.* }}` references for Azure App Service OIDC deployment. If retiring this repository, review and clean up any unused Azure federated identity credentials or app registrations associated with it.

### Safe-Use Notes

- Only run against an Azure Content Safety resource you own or are authorized to use.
- Never commit API keys, `.env` files, or raw moderation payloads containing sensitive personal data.

---

## Known Limitations

- **Superseded prototype:** Kept as an intermediate snapshot; use [`MediaGuard3`](https://github.com/Bot-Manav/MediaGuard3) for the fuller project iteration.
- **No active deployment:** There is no live hosted demo (the historical Azure App Service site was disabled and the deploy workflow was removed).
- **Failure classification edge case:** In `modules/ai_analysis.py`, when `image` and/or `text` moderation fails, `risks` excludes failed modalities and defaults `max_risk` to `0.0`, which maps to `classification: "safe"` even if every submitted modality returned `analysis_failed: True`. (The UI does still show per-modality errors for those sections.)
- **Upload validation:** `app.py` relies on Streamlit's extension filter (`png`, `jpg`, `jpeg`, `bmp`, `webp`) and does not run content/header verification (e.g., `Image.verify()`) or enforce an explicit size cap before base64 encoding.
- **File path input:** `AIAnalysisEngine._analyze_image()` accepts a local filesystem path string if called directly from Python, though `app.py` only passes uploaded `bytes`.
- **Unused code / dependency:** `modules/utils.py` helpers (`image_to_bytes`, `require_env`) are not imported anywhere, and `python-dotenv` in `requirements.txt` is not called.
- **Raw output exposure:** `app.py` renders the full Azure response dict under **Raw Output** (`st.json(result)`).
- **Unverified runtime path:** Live Streamlit rendering and real Azure API integration were not tested on the verification host.

---

## Repository Structure

```text
MediaGuard2/
├── .gitignore
├── LICENSE
├── README.md
├── app.py
├── requirements.txt
├── modules/
│   ├── __init__.py
│   ├── ai_analysis.py
│   └── utils.py
└── tests/
    └── test_error_sanitization.py
```

---

## My Role & Team

Authored by **Dedakiya Manavkumar Divyeshbhai** (`Bot-Manav`).

## License

Provided under the [MIT License](LICENSE).
