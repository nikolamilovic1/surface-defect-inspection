# OpenVINO with access to the integrated GPU and the NPU, plus what `sdi.edge benchmark` needs.
# The official image ships the GPU and NPU user-space drivers, so nothing is installed on the host.
# --device passes the iGPU (/dev/dri) and the NPU (/dev/accel) in, --group-add the group that may
# use them, and --user your own id, so the results written to runs/ belong to you.
#
#   docker build -f edge/Dockerfile -t sdi-edge .
#   docker run --rm --user "$(id -u):$(id -g)" --device /dev/dri --device /dev/accel \
#     --group-add $(stat -c %g /dev/dri/renderD128) --group-add $(stat -c %g /dev/accel/accel0) \
#     -v "$PWD/data:/app/data:ro" -v "$PWD/runs:/app/runs" sdi-edge \
#     benchmark --onnx runs/unet-r18/model.onnx --int8 runs/unet-r18/model_int8.xml \
#     --out runs/unet-r18/edge --runtimes openvino --name openvino
FROM openvino/ubuntu24_runtime:2026.5.1

USER root
RUN /opt/venv/bin/pip install --no-cache-dir opencv-python-headless==5.1.0.95 scikit-learn==1.10.0
USER openvino

WORKDIR /app
COPY sdi ./sdi
ENTRYPOINT ["python3", "-m", "sdi.edge"]
