from accelerate import Accelerator
from datasets.datasets_registry import GaussianConfig, GaussianMixtureConfig, PhateFromTrajectoryConfig


from accelerate import Accelerator
from datasets.datasets_registry import GaussianConfig, CircleConfig, BiotineConfig
import os


# Commentary :


class ExperimentConfig:
    def __init__(self):
        # ───── Reproducibility
        self.seed = 42

        # ───── Experiment Info
        self.project_name = "DSBM_N_BRIDGES"
        self.experiment_dir = "experiments_debug"
        self.experiment_name = "debug_inference_test_06"
        self.experiment_type = "latent"

        # ───── Data Parameters
        self.dim = 100
        self.batch_size = 256
        self.n_distributions = 5
        self.separation_train_test = True
        self.nb_points_test = 1000
        self.leave_out_list = []

        # ───── Dataset Configuration
        self.distributions = DistributionConfig(dim=self.dim)

        # ───── Simulation Parameters

        self.first_coupling = "ind"
        self.sigma = 0.5
        self.num_simulation_steps = 60
        self.nb_inner_opt_steps = 50000
        self.nb_outer_iterations = 20
        self.eps = 1e-3


        # ───── EMA Parameters

        self.ema = True
        self.decay_ema = 0.999


        # Warmup epoch

        self.warmup = True
        self.warmup_nb_inner_opt_steps = 100000
        self.warmup_epoch = 0
        # ───── Optimization
        self.lr = 2e-4
        self.grad_clip = 20
        self.optimizer_type = "adam"
        self.optimizer_params = {"betas": (0.9, 0.999), "weight_decay": 0.0}

        # --- Network General

        self.model_name = "mlp"

        # ───── Network: Forward score model

        self.net_fwd_layers = [256, 256,]
        self.net_fwd_time_dim = 128

        # ───── Network: Backward score model
        self.net_bwd_layers = [256, 256,]
        self.net_bwd_time_dim = 128

        # ----- Inference

        self.sigma_inference = 0.1
        self.num_sample_metric = 1000

        # ───── Visualisation
        self.fps = 20

        self.plot_vis = False
        self.log_wandb_traj = True
        self.plot_vis_n_epoch = 1
        self.num_sample_vis = 1024
        self.plot_traj = False
        self.number_traj = 20

        # ───── Metric

        self.log_wandb_loss = True

        self.display_swd = False
        self.log_wandb_swd = False
        self.display_swd_n_epoch = 1

    
        self.display_mmd = False
        self.log_wandb_mmd = False
        self.display_mmd_n_epoch = 1
        self.mmd_kernel = "rbf"  # Options: "gaussian", "laplacian", "energy", "rbf"
        self.mmd_blur = 1.0 
        
        self.display_energy = False
        self.log_wandb_energy = False
        self.display_energy_n_epoch = 1


        # ───── Save Networks

        self.save_networks = True
        self.save_networks_n_epoch = 1

        # ───── Accelerator
        self.accelerator = Accelerator()

        self.gpu_id = 2

        # ───── Debug

        self.debug = True

def get_file_path(base_dir, time):
    return os.path.join(base_dir, f"time_{time}.pt")

class DistributionConfig:
    def __init__(self, dim:int, n_samples: int = 2381):
        self.dim = dim
        
        base_dir = "/projects/static2dynamic/datasets/biotine/SD2_latent_codes"

        times = list(range(19))
        self.distributions_list = [
            BiotineConfig(
                time=t,
                dim=dim,
                file_path=get_file_path(base_dir, t + 1),
            )
            for t in times
        ]
        