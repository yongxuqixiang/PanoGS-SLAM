import atexit
import importlib.machinery
import os
import signal
import sys
import time
from argparse import ArgumentParser
from datetime import datetime
import queue
from queue import Empty
import threading


def _prefer_inplace_submodules():
    """Prepend locally built in-place CUDA extensions matching this Python ABI."""
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    valid_names = {f"_C{suf}" for suf in importlib.machinery.EXTENSION_SUFFIXES}
    added = []
    for rel_dir, pkg_name in (
        ("submodules/odgs-gaussian-rasterization", "odgs_gaussian_rasterization"),
        ("submodules/simple-knn", "simple_knn"),
    ):
        sub_dir = os.path.join(repo_dir, rel_dir)
        pkg_dir = os.path.join(sub_dir, pkg_name)
        if os.path.isdir(pkg_dir) and any(
            os.path.isfile(os.path.join(pkg_dir, name)) for name in valid_names
        ):
            while sub_dir in sys.path:
                sys.path.remove(sub_dir)
            sys.path.insert(0, sub_dir)
            added.append(sub_dir)
    if added:
        existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        merged = added + [p for p in existing if p not in added]
        os.environ["PYTHONPATH"] = os.pathsep.join(merged)


_prefer_inplace_submodules()

import torch
import torch.multiprocessing as mp
import yaml
from munch import munchify

import wandb
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.system_utils import mkdir_p
from gui import gui_utils
from utils.config_utils import load_config
from utils.dataset import load_dataset
from utils.eval_utils import eval_ate, save_gaussians, eval_panoramic_rendering
from utils.logging_utils import Log
from utils.multiprocessing_utils import FakeQueue, clone_obj
from utils.slam_backend import BackEnd
from utils.slam_frontend import FrontEnd


class SLAM:
    def __init__(self, config, save_dir=None):
        # Resolution-aware PanoGS-SLAM v2 defaults (every knob remains individually overridable via env)
        width = int(config.get("Dataset", {}).get("width", 960))
        mapping_itr_num = int(config.get("Training", {}).get("mapping_itr_num", 30))
        rt_mode = os.environ.get("PANOGS_4K_REALTIME", "").strip().lower()

        os.environ.setdefault("PANOGS_FAST_ENGINE", "1")
        os.environ.setdefault("PANOGS_DEPTH_MODE", "geo_init")
        os.environ.setdefault("PANOGS_INIT_PRUNE_COVIZ", "1")
        os.environ.setdefault("PANOGS_LOCAL_OCC_PRUNE", "1")
        os.environ.setdefault("PANOGS_BACKEND_YIELD_FE", "1")
        os.environ.setdefault("PANOGS_SKIP_MID_ATE", "1")
        os.environ.setdefault("PANOGS_INIT_IDLE_MAX", "0")
        os.environ.setdefault("PANOGS_MAX_ANISO", "2.0")
        os.environ.setdefault("PANOGS_SURFEL_REG", "1")
        os.environ.setdefault("PANOGS_MAX_ELONG", "2.2")
        os.environ.setdefault("PANOGS_MAX_FLAT", "6.0")
        os.environ.setdefault("PANOGS_RANDOM_BG_MAP", "1")
        os.environ.setdefault("PANOGS_MIN_OPACITY", "0.25")
        os.environ.setdefault("PANOGS_MAP_SIZE_TH", str(max(64, width // 12)))
        os.environ.setdefault("PANOGS_FAST_REFINE", "1")
        os.environ.setdefault("PANOGS_NONKF_PROP", "sim3_bridge")
        os.environ.setdefault("PANOGS_NONKF_ONLINE", "1")
        os.environ.setdefault("PANOGS_INIT_KF_STALL_FRAMES", "12")

        if width >= 2048:
            # High-res / 4K real-time engine: 3-level CUDA-Graph pyramid + CV prediction + half-res mapping
            os.environ.setdefault("PANOGS_MAP_VIEW_CHUNK", "2")
            os.environ.setdefault("PANOGS_SCALING_LR_SCALE", "1.0")
            os.environ.setdefault("PANOGS_PYRAMID_TRACK", "1")
            os.environ.setdefault("PANOGS_PYRAMID_INIT_SCHEDULE", "45,10,4")
            os.environ.setdefault("PANOGS_PYRAMID_LRS", "1.0,0.35,0.12")
            os.environ.setdefault("PANOGS_TRACK_EARLY_STOP", "0.0")
            os.environ.setdefault("PANOGS_CV_PREDICT", "1")
            os.environ.setdefault("PANOGS_CV_DAMPING", "0.95")
            os.environ.setdefault("PANOGS_MAP_SCALE_DIV", "2")
            os.environ.setdefault("PANOGS_MAP_POSE_LR_SCALE", "0.35")
            os.environ.setdefault("PANOGS_INIT_TILE_PROB", "1.0")
            os.environ.setdefault("PANOGS_INIT_KF_TILE_PROB", "1.0")
            os.environ.setdefault("PANOGS_BACKEND_IDLE_MAX", "0")
            if rt_mode == "ultra":
                os.environ.setdefault("PANOGS_PYRAMID_SCHEDULE", "6,4,2")
                os.environ.setdefault("PANOGS_STEADY_KF_ITERS", "8")
                os.environ.setdefault("PANOGS_STEADY_TILE_PROB", "0.60")
                os.environ.setdefault("PANOGS_PRUNE_SCALE_DIV", "4")
                os.environ.setdefault("PANOGS_MAX_KF_LAG", "8")
            elif rt_mode == "fast":
                os.environ.setdefault("PANOGS_PYRAMID_SCHEDULE", "6,4,2")
                os.environ.setdefault("PANOGS_STEADY_KF_ITERS", "10")
                os.environ.setdefault("PANOGS_STEADY_TILE_PROB", "1.0")
                os.environ.setdefault("PANOGS_PRUNE_SCALE_DIV", "0")
                os.environ.setdefault("PANOGS_MAX_KF_LAG", "9")
            else:
                os.environ.setdefault("PANOGS_PYRAMID_SCHEDULE", "6,4,2")
                os.environ.setdefault("PANOGS_STEADY_KF_ITERS", "10")
                os.environ.setdefault("PANOGS_STEADY_TILE_PROB", "1.0")
                os.environ.setdefault("PANOGS_PRUNE_SCALE_DIV", "0")
                os.environ.setdefault("PANOGS_MAX_KF_LAG", "8")
        else:
            # Standard resolution (e.g. 960x480): fast no-BiFuse 2-level CV-adaptive CUDA-Graph + full-res init + fused prune
            os.environ.setdefault("PANOGS_MAP_VIEW_CHUNK", "0")
            os.environ.setdefault("PANOGS_PYRAMID_TRACK", "1")
            os.environ.setdefault("PANOGS_PYRAMID_INIT_SCHEDULE", "0,18,16")
            os.environ.setdefault("PANOGS_PYRAMID_SCHEDULE", "0,10,12")
            os.environ.setdefault("PANOGS_PYRAMID_FALLBACK_SCHEDULE", "0,18,14")
            os.environ.setdefault("PANOGS_PYRAMID_LRS", "1.0,1.3,0.45")
            os.environ.setdefault("PANOGS_CV_PREDICT", "1")
            os.environ.setdefault("PANOGS_CV_IN_INIT", "1")
            os.environ.setdefault("PANOGS_CV_DAMPING", "0.95")
            os.environ.setdefault("PANOGS_MAP_SCALE_DIV", "1")
            os.environ.setdefault("PANOGS_MAP_POSE_LR_SCALE", "0.5")
            os.environ.setdefault("PANOGS_SCALING_LR_SCALE", "0.50")
            os.environ.setdefault("PANOGS_INIT_ITERS", "60")
            os.environ.setdefault("PANOGS_INIT_KF_ITERS", "80")
            os.environ.setdefault("PANOGS_INIT_BA_ITERS", "80")
            os.environ.setdefault("PANOGS_INIT_COARSE_RATIO", "0.0")
            os.environ.setdefault("PANOGS_STEADY_KF_ITERS", "25")
            os.environ.setdefault("PANOGS_BACKEND_IDLE_MAX", "0")
            os.environ.setdefault("PANOGS_MAX_KF_LAG", "6")
            os.environ.setdefault("PANOGS_FUSE_PRUNE_VIS", "1")

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        self.config = config
        self.save_dir = save_dir
        self._shutdown_done = False
        self.backend_process = None
        self.gui_process = None
        # Last-resort safety net: whatever path the process leaves by (normal
        # end, exception, SIGTERM), the workers are stopped and their CUDA
        # contexts released instead of being left behind as orphans.
        atexit.register(self._atexit_shutdown)
        model_params = munchify(config["model_params"])
        opt_params = munchify(config["opt_params"])
        pipeline_params = munchify(config["pipeline_params"])
        self.model_params, self.opt_params, self.pipeline_params = (
            model_params,
            opt_params,
            pipeline_params,
        )

        self.live_mode = self.config["Dataset"]["type"] == "realsense"
        # Panoramic sensors rely on the learned depth prior for mapping and
        # two-view-style initialization, matching the original monocular
        # pipeline (metric scale is resolved by the scale-aligned ATE eval).
        self.monocular = self.config["Dataset"]["sensor_type"] == "monocular" or self.config["Dataset"]["sensor_type"] == "Panoramic"
        self.use_spherical_harmonics = self.config["Training"]["spherical_harmonics"]
        self.use_gui = self.config["Results"]["use_gui"]
        if self.live_mode:
            self.use_gui = True
        self.eval_rendering = self.config["Results"]["eval_rendering"]

        model_params.sh_degree = 3 if self.use_spherical_harmonics else 0

        self.gaussians = GaussianModel(model_params.sh_degree, config=self.config)
        self.gaussians.init_lr(6.0)
        self.dataset = load_dataset(
            model_params, model_params.source_path, config=config
        )
        self.gaussians.training_setup(opt_params)
        bg_color = [0, 0, 0]
        self.background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        frontend_queue = queue.Queue()
        backend_queue = queue.Queue()
        self.backend_queue = backend_queue
        self.frontend_queue = frontend_queue
        self.backend_drained = threading.Event()

        q_main2vis = mp.Queue() if self.use_gui else FakeQueue()
        q_vis2main = mp.Queue() if self.use_gui else FakeQueue()
        self.q_main2vis = q_main2vis
        self.q_vis2main = q_vis2main

        self.config["Results"]["save_dir"] = save_dir
        self.config["Training"]["monocular"] = self.monocular

        self.frontend = FrontEnd(self.config)
        self.backend = BackEnd(self.config)

        self.frontend.dataset = self.dataset
        self.frontend.background = self.background
        self.frontend.pipeline_params = self.pipeline_params
        self.frontend.frontend_queue = frontend_queue
        self.frontend.backend_queue = backend_queue
        self.frontend.q_main2vis = q_main2vis
        self.frontend.q_vis2main = q_vis2main
        frontend_busy_event = threading.Event()
        self.frontend.frontend_busy_event = frontend_busy_event
        self.frontend.set_hyperparams()

        self.backend.gaussians = self.gaussians
        self.backend.background = self.background
        self.backend.cameras_extent = 6.0
        self.backend.pipeline_params = self.pipeline_params
        self.backend.opt_params = self.opt_params
        self.backend.frontend_queue = frontend_queue
        self.backend.backend_queue = backend_queue
        self.backend.shutdown_ack = self.backend_drained
        self.backend.live_mode = self.live_mode
        self.backend.frontend_busy_event = frontend_busy_event

        self.backend.set_hyperparams()

        self.params_gui = gui_utils.ParamsGUI(
            pipe=self.pipeline_params,
            background=self.background,
            gaussians=self.gaussians,
            q_main2vis=q_main2vis,
            q_vis2main=q_vis2main,
        )

        self._start_event = start
        self._end_event = end

    def _wait_backend_refinement(self):
        while not self.frontend_queue.empty():
            self.frontend_queue.get()
        self.backend_queue.put(["color_refinement"])
        timeout_s = float(os.environ.get("PANOGS_REFINE_TIMEOUT", "600"))
        deadline = (time.monotonic() + timeout_s) if timeout_s > 0 else None
        while True:
            if self.frontend_queue.empty():
                err = getattr(self.backend, "fatal_error", None)
                if err is not None:
                    raise RuntimeError(f"Backend worker failed during refinement: {err}") from err
                if self.backend_process is not None and not self.backend_process.is_alive():
                    raise RuntimeError("Backend worker exited unexpectedly during refinement")
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for refinement")
                time.sleep(0.01)
                continue
            data = self.frontend_queue.get()
            if data[0] == "color_refinement_done":
                if len(data) >= 5 and data[4] is not None:
                    torch.cuda.current_stream().wait_event(data[4])
                return data[1]

    def run(self):
        start = self._start_event
        end = self._end_event
        backend_queue = self.backend_queue

        # Single-process threaded backend sharing the same CUDA context on a dedicated stream
        # Eliminates ~2.5-3s mp.spawn cold start, CUDA IPC serialization overhead, and CudaIPCTypes warnings.
        backend_proc = threading.Thread(target=self.backend.run, daemon=True)
        self.frontend.backend_ref = self.backend
        self.gui_process = None
        if self.use_gui:
            from gui import slam_gui

            gui_proc = mp.Process(
                target=slam_gui.run, args=(self.params_gui,), daemon=True
            )
            gui_proc.start()
            self.gui_process = gui_proc
            time.sleep(5)

        Log("Starting backend")
        backend_proc.start()
        self.backend_process = backend_proc
        self.frontend.backend_process = backend_proc
        Log("Starting frontend")
        try:
            self.frontend.run()
        except BaseException:
            Log("Frontend aborted, shutting down worker processes")
            self.shutdown_workers()
            raise
        backend_queue.put(["pause"])

        end.record()
        torch.cuda.synchronize()
        # empty the frontend queue
        N_frames = len(self.frontend.cameras)
        FPS = N_frames / (start.elapsed_time(end) * 0.001)
        Log("Total time", start.elapsed_time(end) * 0.001, tag="Eval")
        Log("Total FPS", N_frames / (start.elapsed_time(end) * 0.001), tag="Eval")

        run_post_refine = os.environ.get("PANOGS_POST_REFINE", "0") == "1"

        if self.eval_rendering:
            self.gaussians = self.frontend.gaussians
            kf_indices = self.frontend.kf_indices
            pinhole_intrinsics = self.config.get("Results", {}).get("pinhole_intrinsics")
            ATE = eval_ate(
                self.frontend.cameras,
                self.frontend.kf_indices,
                self.save_dir,
                0,
                final=True,
                monocular=self.monocular,
            )

            rendering_result = eval_panoramic_rendering(
                self.frontend.cameras,
                self.gaussians,
                self.dataset,
                self.save_dir,
                self.pipeline_params,
                self.background,
                kf_indices=kf_indices,
                iteration="before_opt",
                pinhole_intrinsics=pinhole_intrinsics,
            )
            columns = ["tag", "psnr", "ssim", "lpips", "RMSE ATE", "FPS"]
            metrics_table = wandb.Table(columns=columns)
            metrics_table.add_data(
                "Before",
                rendering_result["mean_psnr"],
                rendering_result["mean_ssim"],
                rendering_result["mean_lpips"],
                ATE,
                FPS,
            )

            if run_post_refine:
                self.gaussians = self._wait_backend_refinement()
                rendering_result = eval_panoramic_rendering(
                    self.frontend.cameras,
                    self.gaussians,
                    self.dataset,
                    self.save_dir,
                    self.pipeline_params,
                    self.background,
                    kf_indices=kf_indices,
                    iteration="after_opt",
                    pinhole_intrinsics=pinhole_intrinsics,
                )
                metrics_table.add_data(
                    "After",
                    rendering_result["mean_psnr"],
                    rendering_result["mean_ssim"],
                    rendering_result["mean_lpips"],
                    ATE,
                    FPS,
                )
                save_gaussians(self.gaussians, self.save_dir, "final_after_opt", final=True)

            if self.save_dir is not None:
                wandb.log({"Metrics": metrics_table})
        elif run_post_refine:
            self.gaussians = self._wait_backend_refinement()
            if self.save_dir:
                save_gaussians(self.gaussians, self.save_dir, "final_after_opt", final=True)

        self.shutdown_workers()

    def shutdown_workers(self):
        """Stop the worker processes and release CUDA / queue resources.

        Idempotent: called both on the normal exit path and from the exception
        path, so a crash or Ctrl-C cannot leak VRAM through orphaned children.
        """
        if self._shutdown_done:
            return
        self._shutdown_done = True

        if self.use_gui and self.gui_process is not None and self.gui_process.is_alive():
            try:
                self.q_main2vis.put(gui_utils.GaussianPacket(finish=True))
            except Exception as e:
                Log(f"Failed to notify the GUI process: {e}")

        if self.backend_process is not None and self.backend_process.is_alive():
            try:
                self.backend_queue.put(["stop"])
                deadline = time.monotonic() + 15
                while self.backend_process.is_alive() and time.monotonic() < deadline:
                    try:
                        message = self.frontend_queue.get(timeout=0.1)
                    except Empty:
                        continue
                    if message[0] == "stopped":
                        break
                    del message
                # Copy the last shared maps while their producer is still alive.
                front_map = self.frontend.gaussians
                if front_map is not None:
                    self.frontend.gaussians = clone_obj(front_map)
                if self.gaussians is not None:
                    self.gaussians = (self.frontend.gaussians if self.gaussians is front_map
                                      else clone_obj(self.gaussians))
                self.frontend.occ_aware_visibility.clear()
                del front_map
            except Exception as e:
                Log(f"Failed to shut down the backend cleanly: {e}")
            finally:
                self.backend_drained.set()

        for name, proc in (
            ("Backend", self.backend_process),
            ("GUI", self.gui_process),
        ):
            if proc is None:
                continue
            if isinstance(proc, threading.Thread):
                if proc.ident is None:
                    continue
            elif proc.pid is None:
                continue
            proc.join(timeout=15.0)
            if proc.is_alive():
                if hasattr(proc, "terminate"):
                    Log(f"{name} process did not exit in time, terminating")
                    proc.terminate()
                    proc.join(timeout=5.0)
                if proc.is_alive() and hasattr(proc, "kill"):
                    proc.kill()
                    proc.join(timeout=5.0)
            if proc.is_alive():
                Log(f"{name} worker is still alive, VRAM may leak")
            else:
                Log(f"{name} stopped and joined the main thread")

        # Release any CUDA memory held by this process (including IPC handles
        # shared with the workers) before the interpreter exits.
        try:
            if torch.cuda.is_available():
                torch.cuda.ipc_collect()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _atexit_shutdown(self):
        """atexit wrapper: never let a shutdown error mask the real one."""
        try:
            self.shutdown_workers()
        except Exception:
            pass


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument("--config", type=str)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--refine", action="store_true", help="Run fast post-SLAM hole-seeded surfel refinement")

    args = parser.parse_args(sys.argv[1:])

    assert args.config is not None, "--config is required"
    if args.refine:
        os.environ["PANOGS_POST_REFINE"] = "1"

    def _handle_termination(signum, _frame):
        # Turn SIGTERM into a normal exception so that the try/finally path in
        # SLAM can terminate the workers and release their CUDA contexts.
        raise SystemExit(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_termination)

    mp.set_start_method("spawn")

    config = load_config(args.config)
    save_dir = None

    if args.eval:
        Log("Running PanoGS-SLAM in Evaluation Mode")
        Log("Following config will be overriden")
        Log("\tsave_results=True")
        config["Results"]["save_results"] = True
        Log("\tuse_gui=False")
        config["Results"]["use_gui"] = False
        Log("\teval_rendering=True")
        config["Results"]["eval_rendering"] = True
        Log("\tuse_wandb=True")
        config["Results"]["use_wandb"] = True

    if config["Results"]["save_results"]:
        mkdir_p(config["Results"]["save_dir"])
        current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        dataset_path = config["Dataset"]["dataset_path"]
        path_parts = [p for p in os.path.normpath(dataset_path).split(os.sep) if p]
        if len(path_parts) >= 2:
            dataset_tag = f"{path_parts[-2]}_{path_parts[-1]}"
        elif len(path_parts) == 1:
            dataset_tag = path_parts[-1]
        else:
            dataset_tag = "dataset"
        save_dir = os.path.join(
            config["Results"]["save_dir"], dataset_tag, current_datetime
        )
        tmp = args.config
        tmp = tmp.split(".")[0]
        config["Results"]["save_dir"] = save_dir
        mkdir_p(save_dir)
        with open(os.path.join(save_dir, "config.yml"), "w") as file:
            documents = yaml.dump(config, file)
        Log("saving results in " + save_dir)
        run = wandb.init(
            project="PanoGS-SLAM",
            name=f"{tmp}_{current_datetime}",
            config=config,
            mode=None if config["Results"]["use_wandb"] else "disabled",
        )
        wandb.define_metric("frame_idx")
        wandb.define_metric("ate*", step_metric="frame_idx")

    slam = None
    try:
        slam = SLAM(config, save_dir=save_dir)
        slam.run()
    finally:
        # Covers failures raised after the frontend loop (evaluation, saving),
        # which would otherwise leave the backend process holding VRAM.
        try:
            if slam is not None:
                slam.shutdown_workers()
        finally:
            if config["Results"]["save_results"]:
                wandb.finish()

    # All done
    Log("Done.")
