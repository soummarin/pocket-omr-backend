# Pocket OMR: Backend

**Grade multiple-choice exams from smartphone photos. A teacher photographs the filled answer sheets, and the system identifies each student from their handwritten name, reads the bubbles and returns the grades. No scanner needed.**

This is the core service of Pocket OMR: the REST API used by the React web app and the [Flutter mobile app](https://github.com/Inesaini/pocket-omr-mobile), printable sheet generation, scan storage, and the computer-vision pipeline that grades each sheet.

![System architecture](_docimg/architecture.png)

## Highlights

- **Computer vision in production:** page detection and perspective correction, a YOLOv8 bubble detector, a CNN bubble classifier, and a MobileNetV3 handwriting recognizer, all run behind an API.
- **Reliable by design:** unsure or double-marked answers are flagged for the teacher instead of being graded silently, and failed sheets stay pending so they can be regraded.
- **Fully async FastAPI** on PostgreSQL (SQLAlchemy 2.0 + Alembic), with MinIO object storage, JWT authentication with refresh-token rotation, and Docker Compose.
- **Tested:** 52 pytest tests covering authentication, exams, PDF generation and bubble grading; linted with Ruff.

**Stack:** Python 3.12 · FastAPI · PostgreSQL · SQLAlchemy · Alembic · PyTorch · YOLOv8 · OpenCV · MinIO · ReportLab · Docker

## My contribution

I built this entire backend: the REST API, the data model and migrations, authentication,
exam and submission management, sheet storage, PDF generation, and the grading service that
runs the recognition models on uploaded sheets. I also added the student list feature, which
imports a class roster from Excel or CSV and matches each graded sheet to a student.

On the machine-learning side, I contributed to the handwritten name recognition model and
to the sheet segmentation pipeline, both of which this backend runs in production.

Beyond this repository, I built the whole
[mobile app](https://github.com/Inesaini/pocket-omr-mobile) and improved the web frontend:
I connected it to this API, added the student list to the exam setup (manual entry and
import from Excel or CSV), reworked the grid and correction sheets, and added the export of
student grades to Excel.

## What it does

- **Exam management:** teachers create exams with questions, answer keys and per-question
  points, and import the class roster from `.xlsx` / `.xls` / `.csv`.
- **Sheet generation:** produces printable PDF question sheets, answer grids and correction
  sheets, each carrying a QR code and alignment markers.
- **Automatic grading:** a photographed sheet (or a `.zip` of a whole class) is segmented,
  the student is identified from their handwriting, the bubbles are read, and the score is
  computed against the answer key.
- **Human review where it matters:** questions the model is unsure about, or that the
  student double-marked, are flagged for the teacher instead of being silently graded.
- **Results:** per-student results, average score and confidence per exam, and export to
  Excel.
- **Accounts:** JWT authentication with refresh-token rotation, logout revocation and
  password reset by email code.

## Web app screenshots

The React web app that teachers use to build exams and print sheets, backed by this API.

| Exam list | Create an exam |
| :---: | :---: |
| ![Exam list](_docimg/web/exam-list.png) | ![Create an exam](_docimg/web/create-exam.png) |
| **Questions and answer key** | **Question sheet** |
| ![Questions](_docimg/web/questions.png) | ![Question sheet](_docimg/web/question-sheet.png) |
| **Answer grid sheet** | **Correction sheet** |
| ![Grid sheet](_docimg/web/grid-sheet.png) | ![Correction sheet](_docimg/web/correction-sheet.png) |

## Grading pipeline

![Grading pipeline](_docimg/pipeline.png)

For each uploaded sheet:

1. **Precheck and store:** unreadable photos are rejected early (returned in `failedSheets`); accepted images are saved
   to MinIO.
2. **Segment:** the page is located, oriented using the QR code and margin markers, warped
   to a canonical A4 canvas, cleaned of shadows, and cropped into a *personal info* region
   and an *answers* region (`app/recognition/sheet_pipeline_v11.py`).
3. **Read the name:** character boxes are detected, each handwritten character is
   classified by a MobileNetV3 CNN, and field rules correct look-alikes (`O`/`0`, `I`/`1`,
   `S`/`5`).
4. **Match the student:** the recognised name, group and registration number are
   fuzzy-matched against the roster with a weighted Levenshtein distance. Unmatched sheets
   keep the recognised name and are flagged for review.
5. **Read the answers:** a YOLOv8 detector finds every bubble, the boxes are ordered into
   a question × choice grid, and a small CNN classifies each bubble as filled or empty
   (with a local-contrast ink safety net for faint marks).
6. **Score:** a question earns its points on an exact-set match against the answer key
   (supporting single and multiple-correct questions). Low-confidence, double-marked, or
   safety-net-rescued questions are flagged for review.
7. **Persist:** the result is saved as a `StudentSubmission` and the exam's totals are
   recomputed.

If any step fails, the sheet is kept as **pending** and can be graded again later with the
regrade endpoint. More detail is in [GRADING.md](GRADING.md).

| Scoring | Authentication |
|---|---|
| ![Scoring](_docimg/scoring.png) | ![Auth flow](_docimg/auth.png) |

## Run it

```bash
printf "JWT_SECRET_KEY=%s\n" "$(openssl rand -hex 32)" > .env   # other settings default for local dev
docker compose up -d                                            # PostgreSQL, MinIO and the API
```

API docs: `http://localhost:8000/docs`.

<details>
<summary>Local development without Docker for the API</summary>

### 1. Environment

Create a `.env` file with a JWT signing secret (all other variables default for local dev):

```bash
printf "JWT_SECRET_KEY=%s\n" "$(openssl rand -hex 32)" > .env
```

### 2. Start database and object storage

```bash
docker compose up -d pgsql minio
```

This starts PostgreSQL on port **5434** (database `omr_db_v2`) and MinIO on **9000**
(S3 API) / **9001** (web console). The `omr-sheets` bucket is created automatically on the
first sheet upload.

### 3. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Run migrations

```bash
PYTHONPATH=. alembic upgrade head
```

### 5. Run the server

```bash
fastapi dev app/main.py --port 8000
```

Or with uvicorn directly:

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive API docs are then available at `http://localhost:8000/docs`.

### Full stack (Docker)

```bash
docker compose up -d
```

This starts PostgreSQL, MinIO, and the API server.

</details>

<details>
<summary>Environment variables</summary>

| Variable | Default | Description |
|----------|---------|-------------|
| `API_PORT` | `8000` | Server port |
| `POSTGRES_USER` | `postgres` | DB user |
| `POSTGRES_PASSWORD` | `postgres` | DB password |
| `POSTGRES_DB` | `omr_db_v2` | DB name |
| `POSTGRES_HOST` | `localhost` | DB host |
| `POSTGRES_PORT` | `5434` | DB port |
| `JWT_SECRET_KEY` | *required* | JWT signing secret |
| `JWT_ALGORITHM` | `HS256` | JWT signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `15` | Access token lifetime (minutes) |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token lifetime (days) |
| `SMTP_EMAIL` | `""` | Gmail address for password-reset emails (optional) |
| `SMTP_PASSWORD` | `""` | Gmail app password (optional) |
| `MINIO_ENDPOINT` | `localhost:9000` | MinIO host:port |
| `MINIO_ACCESS_KEY` | `minioadmin` | MinIO access key (root user) |
| `MINIO_SECRET_KEY` | `minioadmin` | MinIO secret key (root password) |
| `MINIO_BUCKET` | `omr-sheets` | Bucket for scanned sheets |
| `MINIO_SECURE` | `false` | Use HTTPS for MinIO |
| `RECOGNITION_MODELS_DIR` | `recognition_models` | Folder holding MobileNetV3 model and labels |
| `SEGMENTATION_PRECHECK` | `true` | Reject unsegmentable uploads before storing/grading |

Bubble model paths and grading thresholds (`BUBBLE_YOLO_PATH`, `BUBBLE_CNN_PATH`,
`BUBBLE_CONF_THRESHOLD`, `BUBBLE_IOU_THRESHOLD`, `BUBBLE_REVIEW_THRESHOLD`) are documented in
[GRADING.md](GRADING.md).

</details>

<details>
<summary>API endpoints</summary>

### Health
- `GET /health` - Health check
- `GET /health/db` - Database health check

### Auth (`/api/v1/auth`)
- `POST /register` - Register new teacher
- `POST /login` - Login
- `GET /me` - Get current user (Bearer token)
- `PUT /me` - Update profile: first/last name, email (Bearer token)
- `POST /refresh` - Refresh tokens
- `POST /logout` - Logout (Bearer token)
- `POST /send-reset-code` - Email a password-reset code
- `POST /verify-reset-code` - Verify a reset code
- `POST /reset-password` - Reset password with a valid code

### Exams (`/api/v1/exams`), all Bearer token
- `POST /api/v1/exams` - Create exam
- `GET /api/v1/exams` - List user's exams
- `GET /{id}` - Get exam
- `PUT /{id}` - Update exam
- `DELETE /{id}` - Delete exam
- `GET /{id}/results.xlsx` - Export the exam's results to Excel

#### Mobile-facing
- `GET /recent` - Recently updated exams
- `GET /to-correct` - Exams still being corrected (`?search=`)
- `GET /history` - All exams with avg score/confidence (`?search=`)
- `GET /{id}/mobile` - Mobile-shaped exam with student results
- `POST /{id}/upload-images` - Upload scanned sheets (images or a `.zip` of images);
  each image is stored in MinIO, graded, and recorded as a `StudentSubmission`
- `DELETE /{id}/submissions/{submission_id}` - Remove one graded paper and its stored image
- `POST /{id}/regrade` - Re-run grading on all pending submissions

### Students (`/api/v1/students`)
- `POST /parse-file` - Parse an uploaded `.xlsx`/`.xls`/`.csv` roster → student names

### Name recognition (no prefix, no auth)
- `POST /roster` - Upload the class list (`.xlsx`/`.xls`) used for student matching
- `POST /grade` - Recognise the handwritten name fields of one or many sheets (images or
  `.zip`) and match them to the roster

### PDF
- `POST /generate-pdf` - Generate PDF sheet: `question_sheet` | `grid_sheet` | `correction_sheet` (no auth)

</details>

<details>
<summary>Project structure and data model</summary>

![Layers](_docimg/layers.png)

```
app/
├── api/v1/endpoints/   # REST endpoints: auth, exams, students, grading, pdf, health
├── schemas/            # Pydantic request/response models
├── services/           # Business logic: auth, exam, grading, name_recognition, roster, storage, pdf, email
├── models/             # SQLAlchemy models: user, exam, questions, submissions
├── recognition/        # OMR pipeline: segmentation, bubble grading, char model, fuzzy match
├── core/               # Configuration and security (JWT)
└── db/                 # Async session management
recognition_models/     # Trained models: YOLOv8 bubble detector, bubble CNN, MobileNetV3
alembic/                # Database migrations (0001..0006)
tests/                  # pytest suite (52 tests)
scripts/                # Asset building, mock data seeding, documentation generator
docker-compose.yml      # PostgreSQL 16 + MinIO + API stack
Dockerfile              # Python 3.12 container image
GRADING.md              # Detailed OMR grading & recognition pipeline docs
```

Data model:

![ER diagram](_docimg/er.png)

</details>

<details>
<summary>Migrations, tests, linting and scripts</summary>

### Migrations

```bash
# Create a new migration
PYTHONPATH=. alembic revision -m "describe change"

# Apply all migrations
PYTHONPATH=. alembic upgrade head

# Rollback one step
PYTHONPATH=. alembic downgrade -1

# Check current version
PYTHONPATH=. alembic current
```

### Tests

Requires a running PostgreSQL instance, `.env` (with `JWT_SECRET_KEY`), and a dedicated
`<POSTGRES_DB>_test` database (`omr_db_v2_test` by default):

```bash
# Create the test database once (when using Docker Compose PostgreSQL)
docker compose exec pgsql createdb -U postgres omr_db_v2_test

# Run all tests
PYTHONPATH=. pytest -v

# Run specific test file
PYTHONPATH=. pytest tests/test_auth.py -v

# Run a single test
PYTHONPATH=. pytest tests/test_auth.py::test_login_success -v
```

### Linting

```bash
ruff check app/ tests/
ruff check --fix app/ tests/
ruff format app/ tests/
```

### Utility scripts

```bash
# Seed sample exams/submissions for the most recently registered user
PYTHONPATH=. python scripts/seed_mock_data.py

# Export/rebuild MobileNetV3 TorchScript model & label map
python scripts/build_recognition_assets.py --help

# Regenerate documentation diagrams (_docimg/) and PDF
python scripts/build_docs_pdf.py
```

</details>

## About the project

Pocket OMR was built as a pluridisciplinary project at the École Supérieure en Informatique
de Sidi Bel Abbès (2025/2026) by a team of six, supervised by Pr. Oussama Serhane. No public
dataset combines OMR bubbles with handwritten character labels, so the team designed its own
answer sheet, collected photographed sheets from volunteer students, and trained the models
on that data.

The system has three parts:

- **Backend** (this repository): API, sheet generation and the grading pipeline
- **Web app:** React + Vite, for teachers to create exams, print sheets and export grades
- **Mobile app:** Flutter, for capturing sheets on site and reviewing results
