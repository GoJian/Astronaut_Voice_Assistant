# Choana speech server: streaming ASR (Nemotron Speech) + TTS (Magpie) on DGX Spark.
#
# The NGC NeMo framework image supplies a CUDA 13 / Blackwell (sm_121) PyTorch
# build for aarch64. From 26.x it no longer bundles nemo_toolkit, so we add it
# from PyPI while pinning the image's own torch stack so pip cannot replace it.
FROM nvcr.io/nvidia/nemo:26.10.01

RUN pip list --format=freeze 2>/dev/null | grep -iE '^(torch|torchaudio|torchvision|triton|numpy|numba)==' > /tmp/pins.txt \
 && cat /tmp/pins.txt \
 && pip install --no-cache-dir -c /tmp/pins.txt \
      "nemo_toolkit[asr,tts]==3.0.0" \
      "aiohttp>=3.9" \
      "soundfile>=0.12" \
      "loguru>=0.7"

# Spoken-number normalization for TTS (see chunking.py).
RUN pip install --no-cache-dir "num2words>=0.5.13"

WORKDIR /app
COPY *.py /app/speech_server/
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
