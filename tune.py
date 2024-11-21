import os 
import random
import string
import datetime
import argparse
import ray 
from ray import tune, air
from ray.tune.logger import pretty_print
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.sac import SACConfig
from ray.rllib.models.catalog import ModelCatalog
from action_dist import BetaDist
from nets import (
    MLPActorModel, MLPQModel, 
    GCNActorModel, GCNQModel, 
    GCNPolicyModel, 
    GATActorModel, GATQModel, 
    GATPolicyModel, 
    FeaStPolicyModel,
)
# from ray.tune.search.bayesopt import BayesOptSearch
# from ray.tune.search.hebo.hebo_search import HEBOSearch
# from ray.tune.search.dragonfly.dragonfly_search import DragonflySearch
from ray.tune.search.hyperopt.hyperopt_search import HyperOptSearch
# from ray.tune.schedulers.hyperband import HyperBandScheduler
# from ray.tune.schedulers.hb_bohb import HyperBandForBOHB
from ray.tune.schedulers.async_hyperband import AsyncHyperBandScheduler

from env import (
    CellularMassingEnv,
)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Tuning script for FLP simulation environments using Ray Rllib.")

    parser.add_argument(
        "--run_id",
        default="tune_mlp_ppo_01",
        type=str,
        help="Experiment ID for logging and saving purposes."
    )
    parser.add_argument(
        "--rl_algo",
        choices=["PPO", "SAC"],
        default="PPO",
        type=str,
        help="Choice of RL algorithm to use for training."
    )
    parser.add_argument(
        "--model_arch",
        choices=["GCN", "GAT", "MLP"],
        default="MLP",
        type=str,
        help="Choice of architecture of deep learning model to use during training."
    )
    parser.add_argument(
        "--tracking_uri",
        default="sqlite:///flprl.db",
        help="Experiment tracking uri for MLflow logging callback."
    )
    parser.add_argument(
        "--n_floors", 
        default=10, 
        type=int, 
        help="Number of floors in the building."
    )
    parser.add_argument(
        "--n_cells_length", 
        default=10, 
        type=int, 
        help="Number of cells at the length of the building."
    )
    parser.add_argument(
        "--n_cells_width", 
        default=10, 
        type=int, 
        help="Number of cells at the width of the building."
    )
    parser.add_argument(
        "--max_steps", 
        default=1000, 
        type=int, 
        help="Maximum steps per episode."
    )
    parser.add_argument(
        "--train_log_eps_freq", 
        default=100, 
        type=int, 
        help="Frequency for logging during training."
    )
    parser.add_argument(
        "--version", 
        default="mlp", 
        type=str, 
        help="Version of the flp gym environment."
    )
    parser.add_argument(
        "--use_her",
        default=True,
        type=bool,
        help="Enable Hindsight Experience Replay (HER)."
    )
    parser.add_argument(
        "--training_iterations", 
        default=50, 
        type=int, 
        help="Number of training iterations."
    )
    parser.add_argument(
        "--training_timesteps", 
        default=1e6, 
        type=int, 
        help="Number of timesteps collected during training."
    )
    parser.add_argument(
        "--num_rollout_workers",
        default=0,
        type=int,
        help="Number of trajectory collection workers."
    )
    parser.add_argument(
        "--num_envs_per_worker",
        default=1,
        type=int,
        help="Number of environment instances per worker."
    )
    parser.add_argument(
        "--num_trials", 
        default=2000, 
        type=int, 
        help="Number of tuning trials."
    )
    parser.add_argument(
        "--max_concurrent",
        default=6,
        type=int,
        help="Number of concurrent hyperparameter search trials."
    )

    return parser.parse_args()

def generate_run_id(length=8):
    # Generate a random string of letters and digits
    random_string = ''.join(random.choices(string.ascii_letters + string.digits, k=length))
    
    # Get the current timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Combine the timestamp with the random string
    random_id = f"{timestamp}_{random_string}"

    return random_id

def tune_agent(args):
    ray.init(num_cpus=args.max_concurrent + 1, local_mode=False, ignore_reinit_error=True)  # initialize ray

    # Environment config
    run_id = generate_run_id()
    log_dir = f"./logs/renders/{args.version}-{run_id}/"
    # Make dir if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    env_name = "cellular-massing-env-v0"

    env_config = {  
        "name": env_name,
        "directory": log_dir,
        "number_of_floors": args.n_floors,
        "number_of_columns": args.n_cells_length, 
        "number_of_rows": args.n_cells_width,
        "max_steps": args.max_steps, # max steps per episode
        "version": args.version, 
        "use_her": args.use_her, 
    } 
    
    # envrionment instance 
    env = CellularMassingEnv(env_config)
    # Register custom environment 
    tune.register_env(env_name, lambda config: CellularMassingEnv(config))

    # register custom models 
    ModelCatalog.register_custom_model("actor_mlp_net", MLPActorModel)
    ModelCatalog.register_custom_model("q_mlp_net", MLPQModel)
    ModelCatalog.register_custom_model("actor_gcn_net", GCNActorModel)
    ModelCatalog.register_custom_model("q_gcn_net", GCNQModel)
    ModelCatalog.register_custom_model("actor_gat_net", GATActorModel)
    ModelCatalog.register_custom_model("q_gat_net", GATQModel)
    ModelCatalog.register_custom_model("gcn_policy_net", GCNPolicyModel)
    ModelCatalog.register_custom_model("gat_policy_net", GATPolicyModel)
    ModelCatalog.register_custom_model("feast_policy_net", FeaStPolicyModel)
    ModelCatalog.register_custom_model("feast_policy_0", FeaStPolicyModel)
    ModelCatalog.register_custom_model("feast_policy_1", FeaStPolicyModel)
    # register custom distribution
    ModelCatalog.register_custom_action_dist("beta_dist", BetaDist)

    
    # model config 
    if args.model_arch == "GCN":
        policy_model_config = dict(
            custom_model="actor_gcn_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=tune.choice([2, 3, 4]),  # tune
            ),
        )
        q_model_config = dict(
            custom_model="q_gcn_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=tune.choice([2, 3, 4]),  # tune
            ),
        )
        ppo_model_config = dict(
            custom_model="gcn_policy_net",
            custom_model_config=dict(
                hidden_dim=tune.choice([32, 64, 128, 256]),  # tune
                num_layers=tune.choice([2, 3, 4]),  # tune
            ),
            custom_action_dist="beta_dist",
        )
    elif args.model_arch == "GAT":
        policy_model_config = dict(
            custom_model="actor_gat_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=tune.choice([2, 3, 4]),  # tune
                num_heads=tune.choice([1, 2, 3]),  # tune
            ),
        )
        q_model_config = dict(
            custom_model="q_gat_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=tune.choice([2, 3, 4]),  # tune
                num_heads=tune.choice([1, 2, 3]),  # tune
            ),
        )
    elif args.model_arch == "MLP":
        policy_model_config = dict(
            custom_model="actor_mlp_net",
            custom_model_config=dict(
                hidden_dim=tune.choice([32, 64, 128, 256]),  # tune
                num_layers=tune.choice([2, 3, 4]),  # tune
            ),
        )
        q_model_config = dict(
            custom_model="q_mlp_net",
            custom_model_config=dict(
                hidden_dim=tune.choice([32, 64, 128, 256]),  # tune
                num_layers=tune.choice([2, 3, 4]),  # tune
            ),
        )
        ppo_model_config = dict(
            fcnet_hiddens=[tune.choice([32, 64, 128, 256]), tune.choice([32, 64, 128, 256])],
            # free_log_std=True,
            custom_action_dist="beta_dist",
        )
    

    if args.rl_algo == "PPO":
        config = (  
            PPOConfig()
            .environment(
                env=CellularMassingEnv,
                env_config=env_config,
                observation_space=env.observation_space,
                action_space=env.action_space,
                # normalize_actions=True,
            )
            .rollouts(
                num_rollout_workers=args.num_rollout_workers,
                num_envs_per_worker=args.num_envs_per_worker,
            #     rollout_fragment_length=200,
            #     create_env_on_local_worker=True,
                batch_mode="truncate_episodes",  # "complete_episodes",
            ) 
            .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", 0))) 
            .framework("torch") 
            .debugging(log_level="ERROR")  # DEBUG, INFO, WARN, or ERROR
            # .evaluation( 
            #     evaluation_num_workers=1,
            #     evaluation_interval=100000, 
            #     evaluation_duration=1, 
            #     evaluation_duration_unit="episodes",
            #     evaluation_parallel_to_training=True,
            # )
            .rl_module(_enable_rl_module_api=False)
            .experimental(
                _disable_preprocessor_api=True,
                _disable_initialize_loss_from_dummy_batch=False,
            )
            .training(
                _enable_learner_api=False,
                model=ppo_model_config,
                gamma=tune.uniform(0.8, 0.9997),  # tune
                train_batch_size=4000,
                lr=tune.loguniform(5e-6, 3e-3),  # tune
                use_critic=True,
                use_gae=True,
                lambda_=tune.uniform(0.9, 1.0),  # tune
                use_kl_loss=True,
                kl_coeff=tune.choice([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),  # tune
                kl_target=tune.uniform(3e-3, 3e-2),  # tune
                sgd_minibatch_size=tune.choice([4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]),  # tune
                num_sgd_iter=tune.randint(3, 31),  # tune
                shuffle_sequences=True,
                vf_loss_coeff=tune.uniform(0.5, 1.0),  # tune
                entropy_coeff=tune.uniform(0.0, 0.01),  # tune
                clip_param=tune.choice([0.1, 0.2, 0.3]),  # tune
                vf_clip_param=10.0,
                grad_clip=tune.choice([None, 0.1, 0.2, 0.3, 0.4]),  # tune
                grad_clip_by=tune.choice(['value', 'norm', 'global_norm']),  # tune
            )
        ) 
    elif args.rl_algo == "SAC":
        # SAC agent config
        config = (
            SACConfig()
            .environment(
                env=CellularMassingEnv,
                env_config=env_config,
                observation_space=env.observation_space,
                action_space=env.action_space,
                normalize_actions=True,
            ) 
            .rollouts(
                num_rollout_workers=args.num_rollout_workers,
                num_envs_per_worker=args.num_envs_per_worker,
                rollout_fragment_length = args.max_steps,
                # preprocessor_pref=None,
                # create_env_on_local_worker=True,
                batch_mode="truncate_episodes",  # "complete_episodes",
            ) 
            .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", 0))) 
            .framework("torch") 
            .debugging(log_level="ERROR")  # DEBUG, INFO, WARN, or ERROR 
            # .evaluation( 
            #     evaluation_num_workers=1,
            #     evaluation_interval=100000, 
            #     evaluation_duration=1, 
            #     evaluation_duration_unit="episodes",
            #     evaluation_parallel_to_training=True,
            # ) 
            .rl_module(_enable_rl_module_api=False)
            .experimental(
                _disable_preprocessor_api=False,
                _disable_initialize_loss_from_dummy_batch=False,
                )
            .training(
                _enable_learner_api=False,
                # model=model_config,
                policy_model_config=policy_model_config,
                q_model_config=q_model_config,
                lr=tune.loguniform(1e-7, 1e-2),  # tune
                gamma=0.99,
                train_batch_size=tune.choice([128, 256, 512, 1024, 2048]),  # tune
                num_steps_sampled_before_learning_starts=tune.choice([1000, 1500, 2000, 4000, 8000, 10000]),  # tune
                twin_q=True,
                tau=tune.loguniform(1e-7, 1e-1),  # tune 
                initial_alpha=tune.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),  # tune 
                target_entropy="auto",
                n_step=tune.choice([1, 2, 4, 8, 16, 32, 64, 128]),  # tune
                store_buffer_in_checkpoints=False,
                replay_buffer_config={
                    "_enable_replay_buffer_api": True,
                    "type": "MultiAgentPrioritizedReplayBuffer",
                    "capacity": tune.choice([int(5e3), int(1e4), int(5e4), int(1e5), int(5e5)]),  # tune
                    # If True prioritized replay buffer will be used.
                    "prioritized_replay": tune.choice([True, False]),  # tune
                    "prioritized_replay_alpha": tune.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),  # tune
                    "prioritized_replay_beta": tune.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),  # tune
                    "prioritized_replay_eps": tune.loguniform(1e-7, 1e-2),  # tune 
                    # Whether to compute priorities already on the remote worker side.
                    "worker_side_prioritization": False,
                },
                training_intensity=None, 
                clip_actions=False,
                grad_clip=None,
                optimization_config={
                    "actor_learning_rate": tune.loguniform(1e-7, 1e-2),  # tune
                    "critic_learning_rate": tune.loguniform(1e-7, 1e-2),  # tune
                    "entropy_learning_rate": tune.loguniform(1e-7, 1e-2),  # tune
                },
                target_network_update_freq=0,
                _deterministic_loss=tune.choice([True, False]),  # tune
                _use_beta_distribution=False,
            )
        )

    # search algorithm
    # optimizer = HEBOSearch(
    #     metric="episode_reward_mean", 
    #     mode="max",
    #     max_concurrent=args.max_concurrent,
    # )

    # optimizer = DragonflySearch(
    #     metric="episode_reward_mean", 
    #     mode="max",
    # )

    optimizer = HyperOptSearch(
        metric="episode_reward_mean", 
        mode="max",
    )

    scheduler = AsyncHyperBandScheduler(
        time_attr = "training_iteration",
        max_t = args.training_iterations,
        grace_period = 25,
    )
    
    tuner = tune.Tuner(
        args.rl_algo,
        tune_config=tune.TuneConfig(
            num_samples=args.num_trials,  # number of hyperparam combination trials
            search_alg=optimizer,
            scheduler=scheduler,
            mode="max",
            metric="episode_reward_mean",
        ),
        run_config=air.RunConfig(
            stop={"training_iteration": args.training_iterations},  # to specify num episodes: "episodes_total": 100
            # storage_path=env_config["tune_run_dir"],
            checkpoint_config=air.CheckpointConfig(
                checkpoint_at_end=None,
            ),
            # callbacks=[
            #     MLflowLoggerCallback(
            #             # tracking_uri=args.mlflow_tracking_uri,
            #             experiment_name=args.run_id,
            #             save_artifact=True,
            #         )
            # ],
            verbose=1,  # 0 = silent, 1 = default, 2 = verbose.
        ),
        param_space=config.to_dict(),
    )
    results = tuner.fit()

    # plot tuning results
    dfs = {result.path: result.metrics_dataframe for result in results}
    [df.episode_reward_mean.plot() for df in dfs.values()]

    # get best hyperparameters
    best_trial = results.get_best_result("episode_reward_mean", mode="max")
    print(best_trial)

    ray.shutdown()

if __name__ == '__main__':
    args = parse_arguments()
    tune_agent(args)