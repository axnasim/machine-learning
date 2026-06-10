# syntax=docker/dockerfile:1.4
# AWS Lambda base image — matches the Python version used in CI
FROM public.ecr.aws/lambda/python:3.11 AS base

# Layer 1: System dependencies — changes least often, cached longest
# Split from Python deps so a requirements.txt change doesn't re-run dnf
RUN --mount=type=cache,target=/var/cache/dnf \
    dnf install -y \
        libGL \
        libglib2.0 \
    && dnf clean all

# ── deps stage ────────────────────────────────────────────────────────────────
FROM base AS deps

# Layer 2: Heavy ML dependencies (torch, opencv) — split into their own file
# so changes to lighter app deps don't bust this expensive layer (~1-2 GB)
COPY requirements.ml.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r requirements.ml.txt

# Layer 3: Remaining app dependencies — changes more often than ML deps
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r requirements.txt

# ── final stage ───────────────────────────────────────────────────────────────
FROM base AS final

# Copy only the installed packages from deps stage, not the build cache
COPY --from=deps /var/lang/lib/python3.11/site-packages/ \
                 /var/lang/lib/python3.11/site-packages/

# Layer 4: Source code — changes most often, last layer to preserve cache above
COPY src/ ./src/

# Lambda handler — points to the handler function in inference.py
# Expected signature: def handler(event, context): ...
CMD ["src/inference/inference.handler"]
