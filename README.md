# Smart Attendance Face Recognition API

A Python-based facial recognition microservice for the Smart Attendance System. It exposes REST endpoints for face detection, student face registration, face recognition, and replacement of an existing face registration.

The service uses **FastAPI**, **InsightFace**, the **buffalo_l** model, **ONNX Runtime**, **OpenCV**, and **NumPy**. It is designed to be called by the Spring Boot attendance backend using a shared internal API key.

**Repository:** https://github.com/nagendrakalivarapu/face-recognition-api

> This repository contains the face-recognition service only. It does not provide the main web application, user login, course management, attendance records, or authorization by institutional user role. Those responsibilities belong to the Spring Boot backend and frontend repositories.

---

## Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Run the API](#run-the-api)
- [API reference](#api-reference)
- [Request authentication](#request-authentication)
- [Image validation](#image-validation)
- [Face processing pipeline](#face-processing-pipeline)
- [Embedding storage and matching](#embedding-storage-and-matching)
- [Integration with Spring Boot](#integration-with-spring-boot)
- [Deployment and persistence](#deployment-and-persistence)
- [Troubleshooting](#troubleshooting)
- [Security and biometric data](#security-and-biometric-data)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This microservice provides the face-processing capability used by the Smart Attendance System.

Its main responsibilities are:

1. Accept an uploaded image.
2. Validate that the file is an allowed image and within configured upload/dimension limits.
3. Detect exactly one sufficiently confident face for face-related processing.
4. Evaluate image quality, including brightness and blur.
5. Generate a normalized face embedding with InsightFace.
6. Store student registration images and embeddings.
7. Compare a submitted embedding with registered student embeddings.
8. Return a recognized student identifier only when the configured threshold and ambiguity-margin checks pass.

The service is designed to run separately from the Spring Boot backend. Spring Boot calls it over HTTP and sends the `X-Face-API-Key` header.

---

## Features

### Face detection
- Detects faces using InsightFace.
- Rejects images with no valid face.
- Rejects images containing multiple valid faces.
- Checks detection confidence and face dimensions.
- Calculates brightness and blur quality measurements.
- Returns structured face-quality information.

### Face registration
- Associates a face image and embedding with a student identifier.
- Prevents normal registration from silently overwriting an existing registration.
- Stores the processed face image as JPEG.
- Stores the embedding as a NumPy `.npy` file.
- Updates an in-memory embedding cache after successful registration.
- Stages files and rolls back registration writes when storage operations fail.

### Face recognition
- Generates a normalized embedding for the submitted image.
- Compares it with loaded student embeddings using cosine similarity (dot product of normalized embeddings).
- Applies a recognition threshold.
- Applies a best-match versus second-best-match margin to reject ambiguous matches.
- Returns the recognized student identifier and confidence when accepted.

### Face replacement
- Requires an existing face registration.
- Stages the new image and embedding.
- Backs up existing files before replacement.
- Updates the in-memory cache after successful replacement.
- Attempts to restore the previous files and cache if replacement fails.

### Internal request authentication
- Uses a shared `FACE_API_KEY`.
- Requires the `X-Face-API-Key` header for face processing operations.
- Uses constant-time key comparison.
- Fails closed when the key is missing or too short.

---

## Architecture

```mermaid
flowchart TD
    BACKEND[Spring Boot Backend]
    API[FastAPI Face API]
    AUTH[Internal API Key Validation]
    IMG[Image Validation]
    MODEL[InsightFace buffalo_l]
    EMB[Embedding Generation]
    MATCH[Similarity Matching]
    CACHE[(In-memory Embedding Cache)]
    FILES[(Persistent Image and Embedding Files)]

    BACKEND -->|Multipart image + X-Face-API-Key| API
    API --> AUTH
    AUTH --> IMG
    IMG --> MODEL
    MODEL --> EMB
    EMB --> MATCH
    MATCH <--> CACHE
    EMB --> FILES
    FILES --> CACHE
```

### Runtime flow

**Registration**
1. Spring Boot sends a student identifier and image as multipart form data.
2. FastAPI authenticates the internal request.
3. The endpoint validates the student identifier and image.
4. The face service detects and evaluates the face.
5. InsightFace produces a normalized embedding.
6. The service saves the image and embedding and updates its cache.

**Recognition**
1. Spring Boot sends an image to the recognition endpoint.
2. FastAPI authenticates and validates the request.
3. InsightFace generates the submitted image's embedding.
4. The service compares the embedding with registered references.
5. The threshold and ambiguity checks determine whether a match is accepted.
6. The service returns the student identifier and confidence, or a structured failure.

**Replacement**
1. Spring Boot sends a student identifier and replacement image.
2. FastAPI authenticates and validates the request.
3. The service confirms an existing registration.
4. It stages the replacement image and embedding and backs up current files.
5. On success it updates the cache; on failure it attempts rollback.

---

## Technology stack

| Technology | Responsibility |
|---|---|
| Python | Service implementation |
| FastAPI | Asynchronous REST API framework |
| Uvicorn | ASGI server |
| InsightFace | Face analysis and embedding extraction |
| buffalo_l | InsightFace model pack |
| ONNX Runtime | Model inference runtime |
| OpenCV | Image loading, resizing, face crop processing, blur analysis, JPEG encoding |
| NumPy | Embedding normalization, storage and similarity calculations |
| Pillow | Uploaded image format and dimension validation |
| Pydantic | API response schemas |
| python-multipart | Multipart upload parsing |

Exact dependency pins are maintained in `requirements.txt`.

---

## Project structure

```text
face-recognition-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── face_model.py
│   ├── routes/
│   │   ├── __init__.py
│   │   └── face.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── face_service.py
│   └── utils/
│       ├── __init__.py
│       ├── cosine_similarity.py
│       └── image_utils.py
├── embeddings/
├── uploads/
└── requirements.txt
```

### Important files

- `app/main.py`: creates the FastAPI application, configures CORS, includes the face router, and defines the root route.
- `app/routes/face.py`: defines the health, detection, registration, recognition and replacement endpoints; enforces the internal API key and validates uploaded images.
- `app/services/face_service.py`: initializes InsightFace, validates face quality, generates embeddings, maintains storage/cache, registers/replaces faces, and performs recognition.
- `app/models/face_model.py`: Pydantic response models for face quality, detection, registration and recognition.
- `app/utils/cosine_similarity.py`: cosine similarity helper for two embeddings.
- `requirements.txt`: pinned Python dependencies.
- `embeddings/`: generated student embedding files.
- `uploads/`: generated registered student face images.

The `embeddings/` and `uploads/` directories are created by the service if they do not already exist.

---

## Requirements

- Python environment compatible with the pinned packages in `requirements.txt`.
- pip.
- Git.
- Sufficient RAM and CPU resources for loading and running the InsightFace model.
- Internet access on first model initialization if the model pack is not already cached.
- A persistent writable filesystem for `embeddings/` and `uploads/`.
- A long, random internal API key shared with the Spring Boot backend.

The current dependency file pins versions such as FastAPI, InsightFace, NumPy, OpenCV, ONNX Runtime, Pillow, Pydantic, and Uvicorn. Some machine/platform combinations may require additional system-level libraries for OpenCV or ONNX Runtime.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nagendrakalivarapu/face-recognition-api.git
cd face-recognition-api
```

### 2. Create a virtual environment

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation fails, inspect the Python version and platform compatibility of the pinned ONNX Runtime, OpenCV, NumPy, and InsightFace packages. Do not arbitrarily upgrade one dependency in isolation without checking compatibility.

---

## Configuration

The service reads its configuration from process environment variables.

### Required variable

| Variable | Required | Description |
|---|---:|---|
| `FACE_API_KEY` | Yes, for protected operations | Shared secret used to authenticate Spring Boot requests |

The key must be at least 32 characters long. Generate a random value rather than choosing a human-readable password.

Example key generation:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Set the value in Linux/macOS:

```bash
export FACE_API_KEY='replace_with_the_generated_random_key'
```

Windows PowerShell:

```powershell
$env:FACE_API_KEY = "replace_with_the_generated_random_key"
```

Use the exact same key in the Spring Boot backend's `FACE_API_KEY` environment variable.

### Model and recognition settings

The service supports the following environment variables:

| Variable | Default | Description |
|---|---:|---|
| `FACE_MODEL` | `buffalo_l` | InsightFace model pack name |
| `FACE_DET_SIZE` | `640` | Face detection input size (square) |
| `FACE_CTX_ID` | `0` | InsightFace execution context |
| `FACE_RECOGNITION_THRESHOLD` | `0.60` | Minimum best-match similarity |
| `FACE_MIN_MARGIN` | `0.02` | Required gap between the best and second-best match when multiple candidates exist |
| `FACE_MIN_DET_SCORE` | `0.50` | Minimum detection confidence |
| `FACE_MIN_FACE_SIZE` | `80` | Minimum detected face width and height, in pixels |
| `FACE_MIN_BLUR_SCORE` | `45` | Minimum face-crop sharpness score |
| `FACE_MIN_BRIGHTNESS` | `35` | Minimum mean grayscale brightness |
| `FACE_MAX_BRIGHTNESS` | `235` | Maximum mean grayscale brightness |
| `FACE_MAX_IMAGE_SIZE` | `1600` | Maximum processed image dimension |
| `FACE_EMBEDDING_DIM` | `512` | Expected embedding dimension |

The service validates these values during initialization. The thresholds are operational tuning parameters, not universal accuracy guarantees. Evaluate them on representative camera images and measure false acceptance and false rejection before institutional deployment.

### Local CORS configuration

The current `app/main.py` allows these development frontend origins:

- `http://localhost:5173`
- `http://127.0.0.1:5173`

The CORS configuration currently enables credentials, all methods, and all headers. For production, replace the development allowlist with the exact trusted frontend origin(s) and review whether credentialed CORS is needed. The internal face operations still require the API key.

---

## Run the API

From the repository root, with the virtual environment activated and `FACE_API_KEY` configured:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For local development with automatic reload:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The service will be available at:

- Root: `http://localhost:8000/`
- Health: `http://localhost:8000/face/health`
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

The model is initialized when the face service module is imported. Startup can therefore take longer than a basic FastAPI application, especially when the InsightFace model must be downloaded or initialized.

### Root response

`GET /` returns a simple service-ready response.

### Health response

`GET /face/health` returns a health status. This endpoint is intentionally not protected by the internal API-key dependency in the current route implementation.

---

## API reference

All face endpoints use the `/face` prefix.

| Method | Endpoint | API key required | Purpose |
|---|---|---:|---|
| GET | `/face/health` | No | Service health |
| POST | `/face/detect` | Yes | Detect and assess exactly one face |
| POST | `/face/register` | Yes | Register a student's face |
| POST | `/face/recognize` | Yes | Identify a submitted face |
| PUT | `/face/replace` | Yes | Replace an existing registration |

Protected endpoints require:

```http
X-Face-API-Key: <FACE_API_KEY>
```

### 1. Detect a face

```http
POST /face/detect
Content-Type: multipart/form-data
X-Face-API-Key: <FACE_API_KEY>
```

Multipart field:

| Field | Type | Description |
|---|---|---|
| `image` | File | JPEG or PNG image |

Successful response contains:

- `success`
- `message`
- `faceCount`
- `quality.detectionScore`
- `quality.faceWidth`
- `quality.faceHeight`
- `quality.blurScore`
- `quality.brightness`

The endpoint rejects images that do not meet the configured single-face and quality checks.

### 2. Register a student's face

```http
POST /face/register
Content-Type: multipart/form-data
X-Face-API-Key: <FACE_API_KEY>
```

Multipart fields:

| Field | Type | Description |
|---|---|---|
| `student_id` | Text | Student identifier |
| `image` | File | Student face image |

Student IDs must match:

```text
[A-Za-z0-9_-]{1,64}
```

A successful registration returns the student identifier, relative image/embedding paths, and face-quality information. A second normal registration for the same student is rejected with the `ALREADY_REGISTERED` code rather than silently overwriting existing data.

### 3. Recognize a face

```http
POST /face/recognize
Content-Type: multipart/form-data
X-Face-API-Key: <FACE_API_KEY>
```

Multipart field:

| Field | Type | Description |
|---|---|---|
| `image` | File | Image containing one face |

Successful response:

```json
{
  "success": true,
  "message": "Face recognized successfully.",
  "studentId": "STU001",
  "confidence": 0.82
}
```

The confidence value is the similarity score used by this implementation; it is not a calibrated probability that the identity is correct.

A failed/unknown match returns `success: false` and a code such as:

- `UNKNOWN_PERSON`
- `AMBIGUOUS_MATCH`
- `NO_REGISTERED_STUDENTS`
- An image or face-quality validation code

### 4. Replace a registered face

```http
PUT /face/replace
Content-Type: multipart/form-data
X-Face-API-Key: <FACE_API_KEY>
```

Multipart fields:

| Field | Type | Description |
|---|---|---|
| `student_id` | Text | Existing student identifier |
| `image` | File | New face image |

The service requires an existing registration and attempts to preserve/restore the old image and embedding if an update fails.

**Authorization boundary:** The face service checks only the shared internal API key. It does not know whether the original human user is an administrator, teacher, or student. The Spring Boot backend must enforce the administrator-only replacement rule before calling this endpoint. Do not expose this endpoint directly to end users.

---

## Image validation

The API validates uploaded file content rather than relying only on the filename.

Current upload limits and accepted formats:

| Validation | Limit |
|---|---|
| Maximum upload size | 5 MB |
| Accepted formats | JPEG and PNG |
| Maximum width | 4096 pixels |
| Maximum height | 4096 pixels |
| Maximum total pixels | 16,000,000 |

The face-processing service also resizes images whose largest dimension exceeds `FACE_MAX_IMAGE_SIZE`.

Additional image checks include:

- Empty or corrupted files.
- Valid image decoding.
- Mean brightness within configured limits.
- At least one sufficiently confident face.
- Exactly one valid face.
- Minimum face width and height.
- Minimum face-crop blur/sharpness score.
- Finite, normalized embedding values with the configured dimension.

Uploaded request files are written to temporary files for processing and cleaned up after the operation.

---

## Face processing pipeline

### 1. Image loading and preprocessing

OpenCV reads the validated image as a color image. Very large images are resized while preserving aspect ratio so that the largest side does not exceed `FACE_MAX_IMAGE_SIZE`.

### 2. Brightness validation

The image is converted to grayscale and its mean brightness is calculated.

The configured range is:

```text
FACE_MIN_BRIGHTNESS <= mean brightness <= FACE_MAX_BRIGHTNESS
```

Images outside this range are rejected.

### 3. Face detection

InsightFace's `FaceAnalysis` model detects faces.

The service filters invalid detections and detections below `FACE_MIN_DET_SCORE`. It rejects zero valid faces and more than one valid face.

### 4. Face-size and blur validation

The detected bounding box is checked against `FACE_MIN_FACE_SIZE`.

The face crop's blur score is calculated using the variance of the Laplacian. Values below `FACE_MIN_BLUR_SCORE` are rejected as too blurry.

### 5. Embedding extraction

The service reads InsightFace's normalized embedding when available, otherwise falls back to the raw embedding and normalizes it.

The embedding must:
- Be one-dimensional.
- Contain finite numbers.
- Have a non-zero norm.
- Match `FACE_EMBEDDING_DIM` (512 by default).

### 6. Matching

The recognition service compares the unknown normalized embedding with the stored reference embeddings.

For normalized vectors, cosine similarity is the dot product:

```text
similarity = dot(unknown_embedding, registered_embedding)
```

The best candidate is accepted only when:

```text
best_score >= FACE_RECOGNITION_THRESHOLD
```

When more than one candidate is available, the difference between the best and second-best score must also meet:

```text
best_score - second_best_score >= FACE_MIN_MARGIN
```

This margin check helps reject ambiguous results where two registered identities have similar scores.

---

## Embedding storage and matching

The service maintains two local data directories:

```text
embeddings/
    <student_id>.npy

uploads/
    <student_id>.jpg
```

### Embeddings

- Each student's embedding is stored as a NumPy `.npy` file.
- Embeddings are normalized before storage.
- The implementation supports one embedding vector or a matrix of reference embeddings.
- The configured maximum is 10 reference embeddings per student matrix.
- Files are loaded at startup into an in-memory cache.
- Cache updates are protected by locks.
- Embedding files are loaded with `allow_pickle=False`.
- Files with invalid dimensions, invalid values, unsafe file types, or excessive size are skipped.

### Concurrency and storage safety

The face service uses re-entrant locks for:

- Inference.
- Registration/replacement operations.
- Embedding cache access.

Writes use temporary files and atomic replacement where supported by the filesystem. Registration and replacement include rollback logic around multi-file updates.

### Important persistence requirement

The files in `embeddings/` and `uploads/` are the biometric registration store. They are not stored in MySQL by this service.

Back up both directories securely. If the deployment filesystem is ephemeral, a restart or redeployment can erase registered face data. Attach persistent storage and verify that the same directories are mounted when the application restarts.

The service loads the embedding cache during initialization. If embedding files are changed externally while the process is running, restart the service or implement an explicit reload mechanism before expecting the in-memory cache to reflect those changes.

---

## Integration with Spring Boot

The Smart Attendance Spring Boot backend calls this service through its face-recognition service implementation.

The backend configuration uses:

| Backend property | Environment variable | Local default |
|---|---|---|
| `face.api.url` | `FACE_API_URL` | `http://127.0.0.1:8000` |
| `face.api.key` | `FACE_API_KEY` | No key default |

The backend sends multipart requests and includes:

```http
X-Face-API-Key: <shared-key>
```

The same key must be configured in both applications.

### Integration endpoints

| Backend operation | Face service operation |
|---|---|
| Register student face | `POST /face/register` |
| Recognize face for attendance | `POST /face/recognize` |
| Replace student's registered face | `PUT /face/replace` |

The backend uses the face-service response as an input to its own application workflow. It is responsible for verifying that the recognized student corresponds to the authenticated user and that the attendance session and enrollment rules permit attendance to be recorded.

### Local service addresses

When running both services on the same development computer:

- Spring Boot: `http://localhost:8080`
- Face service: `http://127.0.0.1:8000`

When running in separate Docker containers or separate hosting services, do not use loopback addresses to refer to another service. Use the face service's reachable internal hostname or private service URL.

---

## Deployment and persistence

The face service can be deployed separately from the Spring Boot backend, provided that the backend can reach it over HTTP(S).

Production checklist:

1. Configure `FACE_API_KEY` as a secret in the hosting environment.
2. Configure the identical key in the Spring Boot backend.
3. Use HTTPS or a private trusted network for service-to-service traffic.
4. Restrict network access so only intended callers can reach protected endpoints.
5. Replace the development CORS origins in `app/main.py` with exact trusted browser origins where browser health checks are needed.
6. Provide persistent writable storage for `embeddings/` and `uploads/`.
7. Preserve model cache/files across restarts or ensure the runtime can download/initialize the model.
8. Allocate sufficient memory for model initialization and inference.
9. Monitor startup and request logs.
10. Back up biometric files and test restoration.

### Example production process

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

A production ASGI deployment may use worker/process management appropriate to the host. The current service creates a global `FaceService` instance at import time and initializes its model and in-memory embedding cache in that process. If multiple worker processes are configured, each process may initialize its own model instance and cache; plan CPU/RAM capacity accordingly.

---

## Troubleshooting

### API returns 503 for protected operations

The service returns 503 when `FACE_API_KEY` is missing or shorter than 32 characters.

Set the environment variable and restart the process.

### API returns 401

Check that:
- The request includes `X-Face-API-Key`.
- The supplied key exactly matches the service's `FACE_API_KEY`.
- The key has not accidentally gained whitespace or been changed in only one service.

### Model initialization fails

Check:
- Python and dependency compatibility.
- Availability of the InsightFace model files.
- Network access for initial model download if necessary.
- RAM and runtime compatibility.
- ONNX Runtime installation.

Review the terminal startup logs; the model is initialized during module import.

### No registered students are found

Check that:
- The expected `embeddings/` directory is mounted and writable.
- Valid `.npy` files exist for registered student IDs.
- Files have the configured embedding dimension.
- The files were present when the service started.

The face service builds its in-memory cache during startup.

### Face is not detected

Use `POST /face/detect` and inspect the response code. Improve lighting, position the face closer to the camera, ensure only one person is visible, and avoid blurry images.

### Face is detected but not recognized

Possible causes:
- The student has not been registered.
- The registration image is not representative of the current capture.
- Lighting, camera angle, or image quality differs.
- The threshold is too strict for the collected data.
- Multiple candidates have similarity scores too close to one another.

Do not simply lower the threshold in production to force matches. Calibrate it with representative data and measure false acceptance and false rejection.

### Changes to embedding files are not visible

The current cache is loaded on service initialization. Restart the service after external changes to embedding files.

### Data disappears after deployment

The host may use ephemeral storage. Attach persistent volumes for both `embeddings/` and `uploads/` and restore a verified backup.

---

## Security and biometric data

Face images and face embeddings are biometric information and must be treated as sensitive data.

- Keep the API key secret and use a high-entropy value.
- Never commit real API keys or private configuration.
- Do not expose protected face endpoints directly to public clients.
- Enforce human-user authorization in Spring Boot before invoking registration or replacement.
- Use HTTPS or private service networking.
- Restrict CORS to trusted browser origins.
- Restrict access to uploaded images, embeddings, logs and backups.
- Define consent, retention, deletion, and access policies for biometric information.
- Protect persistent volumes and backups with appropriate access controls.
- Evaluate recognition accuracy, false acceptance, false rejection and demographic performance before operational deployment.
- Do not use the returned similarity score as a calibrated probability.
- Consider liveness/spoofing protections and independent verification as future security enhancements; a face match alone is not proof of a live person.

**Repository hygiene warning:** The current Git tree includes files under `embeddings/` and `uploads/`, as well as Python `__pycache__/` artifacts and IDE metadata. Those data directories contain biometric registration artifacts. They should not normally be committed to a public repository. Remove them from version control, add appropriate ignore rules, and rotate any exposed credentials if applicable. Removing files from the latest commit does not erase them from Git history; consider history cleanup and access review where biometric data has been published.

---

## Contributing

1. Fork the repository.
2. Create a focused feature branch.
3. Implement and locally verify the change.
4. Test detection, registration, recognition, and replacement behavior using authorized test images.
5. Avoid committing biometric images, embedding files, model caches, virtual environments, or secrets.
6. Open a pull request with a clear explanation of behavior and testing.

Suggested ignore rules for local development:

```gitignore
venv/
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.idea/
.env
.env.*
!.env.example
embeddings/*
uploads/*
```

If the project needs empty storage directories in Git, use a harmless placeholder file such as `.gitkeep`; never put actual student images or embeddings in the repository.

---

## License

No license file is included in the repository tree inspected for this README. Add a license if you intend to grant permission for reuse, modification, or distribution.
