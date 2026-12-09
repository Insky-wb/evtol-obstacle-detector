"""Export the trained detector to ONNX / TensorRT and benchmark inference latency.

Benchmarks PyTorch (FP32/FP16), ONNX Runtime (CUDA / CPU) and TensorRT (FP16)
on the same input, so edge-deployment trade-offs can be compared directly.
"""

import argparse
import ctypes
import json
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # keep pinned onnxruntime-gpu version

import numpy as np
import torch


def preload_torch_cuda_libs():
    """Preload CUDA/cuDNN libs bundled with torch so onnxruntime can find them."""
    libdir = Path(torch.__file__).parent / "lib"
    for lib in sorted(libdir.glob("*.so*")):
        try:
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def bench(fn, warmup, runs, sync=lambda: None):
    for _ in range(warmup):
        fn()
    sync()
    lat = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        sync()
        lat.append((time.perf_counter() - t0) * 1000)
    a = np.asarray(lat)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "fps": round(1000 / float(a.mean()), 1),
    }


def export_onnx(weights: Path, out_dir: Path, imgsz: int, batch: int, half: bool = False) -> Path:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    path = YOLO(str(weights)).export(
        format="onnx", imgsz=imgsz, batch=batch, opset=12, simplify=True,
        dynamic=False, half=half
    )
    src = Path(path)
    suffix = "_fp16" if half else ""
    dst = out_dir / f"best_b{batch}{suffix}.onnx"
    if src != dst:
        src.replace(dst)
    print(f"onnx -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def build_engine(onnx_path: Path, engine_path: Path, metadata: dict | None = None) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    else:
        network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    print("building TensorRT engine (this can take 1-3 min) ...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    # Ultralytics engine format: 4-byte JSON length, JSON metadata, then engine bytes
    with open(engine_path, "wb") as f:
        if metadata is not None:
            meta = json.dumps(metadata)
            f.write(len(meta).to_bytes(4, byteorder="little", signed=True))
            f.write(meta.encode())
        f.write(serialized)
    print(f"engine -> {engine_path} ({engine_path.stat().st_size / 1e6:.1f} MB)")
    return engine_path


def read_engine_bytes(engine_path: Path) -> bytes:
    data = engine_path.read_bytes()
    if len(data) > 4:
        n = int.from_bytes(data[:4], byteorder="little", signed=True)
        if 0 < n <= len(data) - 4:
            try:
                json.loads(data[4:4 + n])
                return data[4 + n:]
            except ValueError:
                pass
    return data


class TRTRunner:
    def __init__(self, engine_path: Path):
        import tensorrt as trt

        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(read_engine_bytes(engine_path))
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.io = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = torch.from_numpy(np.zeros(1, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            t = torch.empty(shape, dtype=dtype, device="cuda")
            self.ctx.set_tensor_address(name, t.data_ptr())
            self.io[name] = (t, self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
        self.input_name = next(n for n, (_, is_in) in self.io.items() if is_in)

    def __call__(self, x: torch.Tensor):
        self.io[self.input_name][0].copy_(x)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()


def bench_torch(weights: Path, imgsz: int, batch: int, half: bool, warmup: int, runs: int):
    from ultralytics import YOLO

    model = YOLO(str(weights)).model.eval().to("cuda")
    if half:
        model.half()
    x = torch.zeros(batch, 3, imgsz, imgsz, device="cuda",
                    dtype=torch.float16 if half else torch.float32)
    with torch.inference_mode():
        return bench(lambda: model(x), warmup, runs, torch.cuda.synchronize)


def bench_ort(onnx_path: Path, imgsz: int, batch: int, providers, warmup: int, runs: int):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    out_shape = [d if isinstance(d, int) else batch for d in out.shape]
    binding = sess.io_binding()

    if "CUDAExecutionProvider" in providers:
        x = torch.zeros(batch, 3, imgsz, imgsz, device="cuda", dtype=torch.float32)
        y = torch.empty(out_shape, dtype=torch.float32, device="cuda")
        binding.bind_input(inp.name, "cuda", 0, np.float32, x.shape, x.data_ptr())
        binding.bind_output(out.name, "cuda", 0, np.float32, y.shape, y.data_ptr())
        return bench(lambda: sess.run_with_iobinding(binding), warmup, runs, torch.cuda.synchronize)

    x = np.zeros((batch, 3, imgsz, imgsz), dtype=np.float32)
    y = np.empty(out_shape, dtype=np.float32)
    binding.bind_input(inp.name, "cpu", 0, np.float32, x.shape, x.ctypes.data)
    binding.bind_output(out.name, "cpu", 0, np.float32, y.shape, y.ctypes.data)
    return bench(lambda: sess.run_with_iobinding(binding), warmup, runs)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path,
                   default=root / "runs" / "train" / "evtol_yolov8n" / "weights" / "best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--skip-trt", action="store_true")
    args = p.parse_args()

    preload_torch_cuda_libs()
    out_dir = root / "runs" / "export"

    onnx_path = export_onnx(args.weights, out_dir, args.imgsz, args.batch)

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "runtimes": {},
    }
    x_fp32 = torch.zeros(args.batch, 3, args.imgsz, args.imgsz, device="cuda")

    print("\nbenchmark: torch fp32 ...")
    results["runtimes"]["torch_fp32"] = bench_torch(
        args.weights, args.imgsz, args.batch, False, args.warmup, args.runs)
    print("benchmark: torch fp16 ...")
    results["runtimes"]["torch_fp16"] = bench_torch(
        args.weights, args.imgsz, args.batch, True, args.warmup, args.runs)

    print("benchmark: onnxruntime cuda ...")
    try:
        results["runtimes"]["ort_cuda"] = bench_ort(
            onnx_path, args.imgsz, args.batch, ["CUDAExecutionProvider"], args.warmup, args.runs)
    except Exception as e:
        print(f"  ORT CUDA skipped: {e}")

    print("benchmark: onnxruntime cpu ...")
    try:
        results["runtimes"]["ort_cpu"] = bench_ort(
            onnx_path, args.imgsz, args.batch, ["CPUExecutionProvider"], args.warmup, args.runs)
    except Exception as e:
        print(f"  ORT CPU skipped: {e}")

    if not args.skip_trt:
        try:
            onnx_fp16 = export_onnx(args.weights, out_dir, args.imgsz, args.batch, half=True)
            engine_path = out_dir / f"best_b{args.batch}_fp16.engine"
            meta = {
                "description": "eVTOL obstacle detector (YOLOv8n)",
                "author": "yoloeVTOL demo",
                "stride": 32,
                "task": "detect",
                "batch": args.batch,
                "imgsz": [args.imgsz, args.imgsz],
                "names": {0: "person", 1: "vehicle", 2: "barrier"},
            }
            build_engine(onnx_fp16, engine_path, metadata=meta)
            runner = TRTRunner(engine_path)
            print("benchmark: tensorrt fp16 ...")
            results["runtimes"]["tensorrt_fp16"] = bench(
                lambda: runner(x_fp32), args.warmup, args.runs, torch.cuda.synchronize)
        except Exception as e:
            print(f"  TensorRT skipped: {e}")

    lines = ["", f"=== Latency ({results['gpu']}, batch={args.batch}, {args.imgsz}px) ===",
             f"{'runtime':<18}{'mean_ms':>9}{'p50_ms':>9}{'p95_ms':>9}{'fps':>8}"]
    for name, m in results["runtimes"].items():
        lines.append(f"{name:<18}{m['mean_ms']:>9}{m['p50_ms']:>9}{m['p95_ms']:>9}{m['fps']:>8}")
    print("\n".join(lines))

    import json
    out_json = out_dir / "benchmark.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nresults -> {out_json}")


if __name__ == "__main__":
    main()
