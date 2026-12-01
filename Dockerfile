# Emergency-vehicle detection on DL Streamer (OpenVINO, GStreamer). Build + run with ./run.sh.
FROM intel/dlstreamer:2026.2.0-ubuntu24

# The base image already has Python 3.12, numpy, OpenCV, OpenVINO, PyGObject and ffmpeg
# (used for the siren audio). Only the YAML parser for config.yaml is missing.
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-yaml \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY models ./models
COPY config.yaml ./
COPY src ./src
RUN chmod -R a+rX /app

USER dlstreamer
ENTRYPOINT ["python3", "-m", "src.runners.dls"]
CMD ["--help"]
