import atexit
import importlib.machinery
import os
import signal
import sys
import time
from argparse import ArgumentParser
from datetime import datetime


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
from utils.multiprocessing_utils import FakeQueue
from utils.slam_backend import BackEnd
from utils.slam_frontend import FrontEnd


class SLAM:
    def __init__(self, config, save_dir=None):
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

        frontend_queue = mp.Queue()
        backend_queue = mp.Queue()
        self.frontend_queue = frontend_queue
        self.backend_queue = backend_queue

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
        self.frontend.set_hyperparams()

        self.backend.gaussians = self.gaussians
        self.backend.background = self.background
        self.backend.cameras_extent = 6.0
        self.backend.pipeline_params = self.pipeline_params
        self.backend.opt_params = self.opt_params
        self.backend.frontend_queue = frontend_queue
        self.backend.backend_queue = backend_queue
        self.backend.live_mode = self.live_mode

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

    def run(self):
        start = self._start_event
        end = self._end_event
        frontend_queue = self.frontend_queue
        backend_queue = self.backend_queue

        # Worker processes are daemonised and their handles are kept on `self`
        # so that an aborted run can never leave orphaned children holding on
        # to CUDA contexts (which shows up as leaked VRAM in nvidia-smi).
        backend_proc = mp.Process(target=self.backend.run, daemon=True)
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

        if self.eval_rendering:
            self.gaussians = self.frontend.gaussians
            kf_indices = self.frontend.kf_indices
            ATE = eval_ate(
                self.frontend.cameras,
                self.frontend.kf_indices,
                self.save_dir,
                0,
                final=True,
                monocular=self.monocular,
            )

            pinhole_intrinsics = self.config.get("Results", {}).get("pinhole_intrinsics")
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

            # re-used the frontend queue to retrieve the refined gaussians from the backend.
            while not frontend_queue.empty():
                frontend_queue.get()
            backend_queue.put(["color_refinement"])
            timeout_s = float(os.environ.get("PANOGS_REFINE_TIMEOUT", "1800"))
            deadline = (time.monotonic() + timeout_s) if timeout_s > 0 else None
            while True:
                if frontend_queue.empty():
                    if self.backend_process is not None and not self.backend_process.is_alive():
                        raise RuntimeError("Backend worker exited unexpectedly during color refinement")
                    if deadline is not None and time.monotonic() > deadline:
                        raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for color refinement")
                    time.sleep(0.01)
                    continue
                data = frontend_queue.get()
                if data[0] == "color_refinement_done":
                    self.gaussians = data[1]
                    break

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
            if self.save_dir is not None:
                wandb.log({"Metrics": metrics_table})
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
            except Exception as e:
                Log(f"Failed to notify the backend process: {e}")

        for name, proc in (
            ("Backend", self.backend_process),
            ("GUI", self.gui_process),
        ):
            if proc is None or proc.pid is None:
                continue
            proc.join(timeout=15.0)
            if proc.is_alive():
                Log(f"{name} process did not exit in time, terminating")
                proc.terminate()
                proc.join(timeout=5.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5.0)
            if proc.is_alive():
                Log(f"{name} process is still alive after kill, VRAM may leak")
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

    args = parser.parse_args(sys.argv[1:])

    assert args.config is not None, "--config is required"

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
