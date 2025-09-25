from accelerate import Accelerator
from datasets.datasets_registry import GaussianConfig, GaussianMixtureConfig


from accelerate import Accelerator
from datasets.datasets_registry import GaussianConfig, CircleConfig


# Commentary : 

class ExperimentConfig:
    def __init__(self):
        # ───── Reproducibility
        self.seed = 42

        # ───── Experiment Info
        self.project_name = "DSBM_N_BRIDGES"
        self.experiment_dir = "experiments"
        self.experiment_name = "circle_translation_03"

        # ───── Data Parameters
        self.dim = 2
        self.batch_size = 1024
        self.n_distributions = 4

        # ───── Dataset Configuration
        self.distributions = DistributionConfig(dim=self.dim)

        # ───── Simulation Parameters
        self.warmup_epoch = 20
        self.first_coupling = "ind"
        self.sigma = 0.5
        self.num_simulation_steps = 80
        self.nb_inner_opt_steps = 1000
        self.nb_outer_iterations = 100
        self.eps = 1e-3

        # ───── Optimization
        self.lr = 1e-3
        self.grad_clip = 1.0
        self.optimizer_type = "adam"
        self.optimizer_params = {"betas": (0.9, 0.999), "weight_decay": 0.0}

        # ───── Network: Forward score model
        self.net_fwd_layers = [128, 128, 128]
        self.net_fwd_time_dim = 128

        # ───── Network: Backward score model
        self.net_bwd_layers = [128, 128, 128]
        self.net_bwd_time_dim = 128



        # ───── Visualisation
        self.fps = 20
        self.plot_vis_n_epoch = 5
        self.num_sample_vis = 1000
        self.plot_traj = False
        self.number_traj = 20

        # ───── Accelerator
        self.accelerator = Accelerator()

        self.gpu_id = 2

        # ───── Debug

        self.debug = False


class DistributionConfig:
    def __init__(self, dim: int = 2, n_samples: int = 4000):
        self.dim = dim  # In Experiment Config
        self.n_samples = 5000

        self.distributions_train = [
            CircleConfig(
                center=[0.0, 0.0],
                radius=0.5,
                thickness=0.1,
                n_samples=self.n_samples,
                time=0,
            ),
            CircleConfig(
                center=[4, 4],
                radius=2,
                thickness=0.1,
                n_samples=self.n_samples,
                time=2,
            ),
            CircleConfig(
                center=[2, 1],
                radius=0.5,
                thickness=0.1,
                n_samples=self.n_samples,
                time=4,
            ),
            CircleConfig(
                center=[6, -1],
                radius=3,
                thickness=0.1,
                n_samples=self.n_samples,
                time=6,
            ),
        ]
