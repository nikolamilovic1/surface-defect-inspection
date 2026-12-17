# Surface Defect Inspection

[![tests](https://github.com/nikolamilovic1/surface-defect-inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/nikolamilovic1/surface-defect-inspection/actions/workflows/tests.yml)

Segment defects on industrial surfaces, measure every defect in millimetres, and check the model against the inspectors' own labels. The same training script runs on a laptop or as an Amazon SageMaker job; the model is then exported, quantized to INT8 and benchmarked on edge hardware: the CPU, integrated GPU and NPU of an Intel Core Ultra laptop, and, through Qualcomm AI Hub, two Dragonwing industrial boards and a Snapdragon phone.

## Results

On the 1,004 test images (110 with defects), against the inspectors' masks:

| | Metric | Value | 95% CI |
|---|---|---|---|
| Images | Average precision, defective vs good parts | 0.946 | 0.908 – 0.977 |
| Images | AUROC | 0.968 | |
| Pixels | Dice | 0.777 | 0.737 – 0.818 |
| Pixels | IoU | 0.635 | |
| Defects | Recall (real defects found) | 0.891 | |
| Defects | Precision (reported defects that are real) | 0.757 | |
| Defects | F1 | 0.819 | 0.755 – 0.872 |
| Measurement | Median length error | 0.69 mm | |
| Measurement | Median position error | 0.42 mm | |
| Measurement | Median area error | 3.4 mm² (18%) | |
| Grade | Agreement on a 4-level severity grade (Cohen's kappa, quadratic) | 0.923 | 0.889 – 0.951 |

The image-level average precision is in line with the 95.4% that the dataset's authors report for their own fully supervised model on the same test split ([Božič et al., 2021](https://arxiv.org/abs/2104.06064)), which lies inside the interval above; here with an off-the-shelf U-Net.

![Five test images with the inspectors' and the model's outlines and the measured sizes](docs/examples.png)

**Operating point.** Outlines are drawn at probability 0.5, and the measurements come from them. Whether a region is reported as a defect at all depends on its highest probability, because most false alarms were faint blobs. That cut-off, 0.97, was chosen on the validation images as the strictest one that loses no defect found without it. Moving it trades false alarms for missed defects and leaves the measurements alone (test set, shown for the trade-off only):

| Region confidence | 0.5 | 0.9 | **0.97** | 0.99 | 0.999 |
|---|---|---|---|---|---|
| Precision | 0.65 | 0.70 | **0.76** | 0.85 | 0.93 |
| Recall | 0.90 | 0.89 | **0.89** | 0.87 | 0.83 |
| Median length error (mm) | 0.69 | 0.69 | **0.69** | 0.68 | 0.66 |

Where to sit on this curve is a product decision: what a missed defect costs against a false alarm.

## How it works

```mermaid
flowchart LR
    D["Images + inspectors'<br/>masks (KolektorSDD2)"] --> S3[("Amazon S3")]
    S3 --> T["SageMaker training job<br/>U-Net, ResNet-18<br/>Dice + focal loss"]
    T --> M[("model.pt<br/>in S3")]
    M --> E["Evaluate against<br/>the inspectors<br/>(SageMaker Processing)"]
    M --> X["Export ONNX<br/>quantize INT8 (NNCF)"]
    X --> I["Intel: CPU, iGPU, NPU<br/>(OpenVINO)"]
    X --> Q["Qualcomm devices<br/>(AI Hub)"]
    I --> R["Latency + the same<br/>accuracy and mm metrics"]
    Q --> R
```

1. **Data.** [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/): 3,335 images of real production parts from Kolektor Group, with defect masks drawn by the manufacturer's inspectors. 356 images have defects, which cover a median 1.6% of their image. The official test split stays the test set; 15% of the official training split, stratified, is the validation set. No test image is a copy or near-copy of a training image (checked with file hashes and thumbnail correlation).
2. **Model.** A U-Net with an ImageNet-pretrained ResNet-18 encoder, trained with Dice + focal loss, because defects are under 2% of the pixels. Half of every epoch is drawn from defective images. Images are padded, never resized, so a pixel keeps its physical size.
3. **Measurement.** Each connected region of the predicted mask is one defect. Its area, length, width (minimum-area rectangle) and position are converted to millimetres with a calibration factor. The same code measures the inspectors' masks, so model and inspectors are compared in millimetres. A C++ version (`cpp/`, OpenCV) gives the same numbers; a test builds it and checks that on every push.
4. **Comparison with the inspectors.** Pixel overlap (Dice, IoU), whether defective parts are told apart from good ones (AUROC, average precision), defects found, missed and falsely reported (matched at IoU ≥ 0.1), the error of each measurement, and agreement on a severity grade from the total defect area (Cohen's kappa), with 95% bootstrap intervals over test images. Every setting is chosen on the validation images before the test set is scored.
5. **Edge.** ONNX with a fixed 1 x 3 x 672 x 256 input, post-training INT8 quantization calibrated on training images (half defective), and every runtime, device and precision scored with the same metrics: on the full test set on the laptop, on 40 test images on the Qualcomm devices.

## Edge benchmark

![Latency of one image on each device and precision of an Intel Core Ultra 7 355 laptop](docs/edge_latency.png)

Each configuration is timed on single images, as an inspection station would call it, and scored on the whole test set with the same metrics:

| Device | Runtime | Precision | Latency p50 | Images/s | Dice | Defects P / R | Median length error |
|---|---|---|---|---|---|---|---|
| CPU | ONNX Runtime | FP32 | 48.7 ms | 20.5 | 0.777 | 0.757 / 0.891 | 0.69 mm |
| CPU | OpenVINO | FP32 | 86.0 ms | 11.6 | 0.777 | 0.757 / 0.891 | 0.69 mm |
| CPU | OpenVINO | FP16 | 105.3 ms | 9.5 | 0.777 | 0.757 / 0.891 | 0.69 mm |
| CPU | OpenVINO | INT8 | 20.0 ms | 49.9 | 0.770 | 0.739 / 0.882 | 0.74 mm |
| Integrated GPU | OpenVINO | FP32 | 21.8 ms | 45.8 | 0.777 | 0.757 / 0.891 | 0.69 mm |
| Integrated GPU | OpenVINO | FP16 | 5.8 ms | 172 | 0.777 | 0.757 / 0.891 | 0.69 mm |
| Integrated GPU | OpenVINO | INT8 | 3.5 ms | 288 | 0.771 | 0.750 / 0.882 | 0.75 mm |
| NPU | OpenVINO | FP16 | 4.0 ms | 250 | 0.777 | 0.757 / 0.891 | 0.69 mm |
| NPU | OpenVINO | INT8 | 2.9 ms | 349 | 0.770 | 0.745 / 0.882 | 0.74 mm |

- The integrated GPU and the NPU in FP16 are 8 to 12 times faster than the CPU and find the same defects with the same median errors.
- INT8 is another 1.4 to 1.7 times faster there, at a measurable cost: one more missed defect out of 119 and 0.05 to 0.07 mm more length error. For a system that measures, FP16 on the NPU is the setting to ship; INT8 would need that cost accepted, or quantization-aware training.
- The GPU and NPU runs use OpenVINO's own container (`edge/Dockerfile`), which brings the user-space drivers, so the host needs nothing but its kernel drivers.

```bash
python -m sdi.edge export --checkpoint runs/unet-r18/model.pt --out runs/unet-r18/model.onnx
python -m sdi.edge quantize --onnx runs/unet-r18/model.onnx --out runs/unet-r18/model_int8.xml
python -m sdi.edge benchmark --onnx runs/unet-r18/model.onnx --int8 runs/unet-r18/model_int8.xml \
    --out runs/unet-r18/edge --devices CPU --name host --min-peak 0.97
docker build -f edge/Dockerfile -t sdi-edge .
docker run --rm --user "$(id -u):$(id -g)" --device /dev/dri --device /dev/accel \
    --group-add $(stat -c %g /dev/dri/renderD128) -v "$PWD/data:/app/data:ro" -v "$PWD/runs:/app/runs" sdi-edge \
    benchmark --onnx runs/unet-r18/model.onnx --int8 runs/unet-r18/model_int8.xml \
    --out runs/unet-r18/edge --runtimes openvino --devices GPU NPU --name intel-gpu-npu --min-peak 0.97
```

### On Qualcomm devices

The same ONNX model on physical devices in [Qualcomm AI Hub](https://aihub.qualcomm.com): two Dragonwing industrial boards and a phone. AI Hub quantizes it to INT8 (calibrated on 64 training images, half with defects), compiles the float and the INT8 model for each device with TensorFlow Lite and runs both there. Latency is the median of 80 timed runs on the device. Accuracy is checked on 40 test images (20 with defects, 22 defects in all), the same on every device, against the local FP32 model on the same images:

| Device (chip) | Model | Runs on | Latency p50 | Images/s | Masks vs local FP32 (Dice) | Defects found | Median length error |
|---|---|---|---|---|---|---|---|
| This laptop, ONNX Runtime | FP32 (reference) | CPU | | | | 21 of 22 | 0.60 mm |
| Dragonwing RB3 Gen 2 (QCS6490) | Float | GPU, 54 of 56 layers | 87.0 ms | 11.5 | 0.999 | 21 of 22 | 0.60 mm |
| Dragonwing RB3 Gen 2 (QCS6490) | INT8 | NPU, all layers | 10.1 ms | 98.9 | 0.990 | 21 of 22 | 0.55 mm |
| Dragonwing IQ-9075 (QCS9075) | Float | NPU, all layers | 8.3 ms | 120 | 1.000 | 21 of 22 | 0.60 mm |
| Dragonwing IQ-9075 (QCS9075) | INT8 | NPU, all layers | 1.8 ms | 552 | 0.989 | 21 of 22 | 0.55 mm |
| Galaxy S24 (Snapdragon 8 Gen 3) | Float | NPU, all layers | 3.4 ms | 295 | 1.000 | 21 of 22 | 0.60 mm |
| Galaxy S24 (Snapdragon 8 Gen 3) | INT8 | NPU, all layers | 1.2 ms | 861 | 0.989 | 21 of 22 | 0.55 mm |

- The QCS6490's NPU has no FP16, so the float model falls back to the GPU at 87 ms. INT8 moves every layer to the NPU and is 8.6 times faster: on that board, quantization is what makes the NPU usable.
- The QCS9075 and the Snapdragon 8 Gen 3 run the float model on the NPU in FP16, at 8.3 and 3.4 ms; INT8 brings that to 1.8 and 1.2 ms.
- Every build finds the same 21 of the 22 defects with no false alarm. The float masks match the local model's almost exactly (Dice 0.999 to 1.000), the INT8 masks at 0.989 to 0.990. Forty images cannot show a cost as small as INT8's on the Intel NPU over the full test set (one more missed defect out of 119), so an INT8 build would still be scored on the full test set before it ships.

```bash
pip install qai-hub==0.61.0
qai-hub configure --api_token <token>        # from your AI Hub account page
python -m sdi.qualcomm --onnx runs/unet-r18/model.onnx --out runs/unet-r18/edge --min-peak 0.97 \
    --devices "Dragonwing RB3 Gen 2 Vision Kit" "Dragonwing IQ-9075 EVK" "Samsung Galaxy S24 (Family)"
```

## Run it

```bash
git clone https://github.com/nikolamilovic1/surface-defect-inspection.git
cd surface-defect-inspection
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

bash scripts/download_data.sh                # KolektorSDD2, 853 MB, checksum-verified
python -m sdi.train --out runs/unet-r18      # about 1.5 h on a laptop CPU
python -m sdi.evaluate --checkpoint runs/unet-r18/model.pt
```

The measurement in C++ needs a compiler, CMake and OpenCV's development files (`apt install g++ cmake libopencv-dev`):

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build
cpp/build/measure_defects data/KolektorSDD2/test/20042_GT.png 0.1   # one CSV row per defect, largest first
```

## On Amazon SageMaker

The same training script runs unchanged as a SageMaker training job, in AWS's PyTorch training container on a GPU instance.

```bash
pip install -r requirements-aws.txt
# Test the job first, in Docker on this machine (SageMaker local mode): no AWS account, no cost
python aws/train_sagemaker.py --local --epochs 1 --epoch-size 16 --limit 64

aws login                  # AWS CLI 2.32+: short-term credentials from a console sign-in, no access keys on disk
aws/request_quotas.sh      # new accounts start at 0 training instances; AWS reviews each request
aws/setup.sh               # once: the job's IAM role and an S3 bucket; prints the launch command
python aws/train_sagemaker.py --bucket sagemaker-us-east-1-<account> \
    --role arn:aws:iam::<account>:role/SageMakerExecutionRole-sdi
```

- The data goes to S3 once; the job receives only `sdi/` and `requirements.txt` as its code.
- Managed spot capacity by default (often about 70% cheaper), capped at 2 hours of training and 4 hours of waiting for capacity.
- The job trains, then scores the test split; SageMaker stores `model.pt` and `test_metrics.json` in S3, and the script downloads them to `runs/sagemaker/`.
- The role uses AWS's managed `AmazonSageMakerFullAccess` policy, which allows object access only in buckets with "sagemaker" in the name; a production setup would narrow it to one bucket.
- Set a cost budget with email alerts before the first job.
- `--local` runs the same job definition (code, command, `train` channel, model folder) through the SDK's local mode, in the CPU build of the same AWS image, and unpacks the result into `runs/sagemaker-local/`. It loads data in the main process, because Docker gives the container only 64 MB of shared memory.

So far the training job has run only in local mode: a new AWS account starts with a quota of 0 training instances, in every region, and AWS wants some billing history before it raises one.

### Evaluation as a Processing job

Evaluation does run in the cloud, as a SageMaker Processing job, which is how an evaluation step runs in SageMaker Pipelines. Processing jobs have their own instance quotas, and a new account has some from the start (ml.t3). AWS's PyTorch container on an ml.t3.xlarge downloads the model, the code and the data from S3, chooses the operating point on the validation images, scores the test set and writes `test_metrics.json` back to S3.

```bash
python aws/evaluate_sagemaker.py --local --limit 32     # the same container and command, in Docker here
python aws/evaluate_sagemaker.py --bucket sagemaker-us-east-1-<account> \
    --role arn:aws:iam::<account>:role/SageMakerExecutionRole-sdi
```

The job took 18 minutes and reproduced the laptop's test metrics exactly: Dice 0.777, image AP 0.946, defect F1 0.819, median length error 0.69 mm, kappa 0.923.

## Project layout

```
sdi/
  data.py       KolektorSDD2 index, stratified split, padding
  model.py      U-Net / DeepLabV3+ and the Dice + focal loss
  train.py      training loop; runs unchanged as a SageMaker training job
  measure.py    defects in millimetres from a mask
  metrics.py    pixel overlap and defect matching
  report.py     test metrics, bootstrap intervals, operating point; no PyTorch needed
  evaluate.py   evaluation of a checkpoint on the test set
  edge.py       ONNX export, INT8 quantization, edge benchmark
  qualcomm.py   the same model on Qualcomm devices through Qualcomm AI Hub
  hullcell.py   Hull cell panels: position in mm -> current density
cpp/            the measurement in C++ (OpenCV, CMake), checked against sdi/measure.py
aws/            SageMaker training job (also in local mode), evaluation as a Processing job, quota requests, IAM role and S3 bucket setup
edge/           OpenVINO container with GPU and NPU drivers
scripts/        data download, figures, README tables
tests/          unit tests on synthetic data
```

## Limitations

- KolektorSDD2 does not publish its pixel size. Millimetres use an assumed 0.1 mm per pixel, so they show the method, not physical sizes; with a calibrated camera the same code reports real ones.
- The inspectors' masks are coarse outlines, so a model that draws tighter outlines than the labels is penalised for it.
- A defect drawn in two pieces counts as one hit and one false alarm: 18 of the 59 false alarms at a region confidence of 0.5 are such pieces.
- The validation split has 37 defective images, so the operating point rests on about 40 defects.
- The way the operating point is chosen was revised after a first look at the test results: the first version picked a single threshold by pixel Dice, which turned out to be flat between 0.1 and 0.9 on validation. The final cut-off is still set on validation images only.

## License

The code is under the [MIT license](LICENSE).

KolektorSDD2 is © Kolektor Group / ViCoS, University of Ljubljana, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This repository contains no dataset files; `scripts/download_data.sh` fetches them from the authors. The figure `docs/examples.png` shows five test images with outlines drawn on them and is shared under the same license.
