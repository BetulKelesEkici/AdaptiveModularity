import os
import argparse
import random
import string
import datetime
import ray 
from ray import tune
from ray.rllib.policy.policy import PolicySpec
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.sac import SACConfig
# from ray.rllib.algorithms.td3 import TD3Config
# from ray.rllib.algorithms.a2c import A2CConfig
# from ray.rllib.models.torch.torch_action_dist import TorchBeta
from action_dist import BetaDist
from ray.rllib.models.catalog import ModelCatalog
from nets import (
    MLPActorModel, MLPQModel, 
    GCNActorModel, GCNQModel, 
    GCNPolicyModel, 
    GATActorModel, GATQModel, 
    GATPolicyModel, 
    FeaStPolicyModel,
)
from ray.tune.logger import pretty_print
# import mlflow
# from ray.air.integrations.mlflow import MLflowLoggerCallback, setup_mlflow

from env import (
    CellularMassingEnv,
)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Training script for FLP simulation environments using Ray Rllib.")

    parser.add_argument(
        "--run_id",
        default="ppo_beta_feast_01",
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
        choices=["GCN", "GAT", "FeaSt", "MLP"],
        default="FeaSt",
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
        default=5, 
        type=int, 
        help="Number of floors in the building."
    )
    parser.add_argument(
        "--n_cells_length", 
        default=16, 
        type=int, 
        help="Number of cells at the length of the building."
    )
    parser.add_argument(
        "--n_cells_width", 
        default=16, 
        type=int, 
        help="Number of cells at the width of the building."
    )
    parser.add_argument(
        "--max_steps", 
        default=200, 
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
        choices=["mlp", "gnn"],
        default="gnn", 
        type=str, 
        help="Version of the flp gym environment."
    )
    parser.add_argument(
        "--training_iterations", 
        default=100000, 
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
        "--use_her",
        default=True,
        type=bool,
        help="Enable Hindsight Experience Replay (HER)."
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

def train_agent(args):
    ray.init(num_cpus=args.num_rollout_workers + 1, local_mode=False, ignore_reinit_error=True)  # initialize ray
    # mlflow.set_tracking_uri = args.tracking_uri  # set mlflow tracking uri
    # mlflow.set_experiment = args.run_id  # set mlflow experiment to track all training results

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
        "max_steps": args.max_steps,  # max steps per episode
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
                num_layers=3,
            ),
        )
        q_model_config = dict(
            custom_model="q_gcn_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=3,
            ),
        )
        ppo_model_config = dict(
            custom_model="gcn_policy_net",
            custom_model_config=dict(
                hidden_dim=64,
                num_layers=3,
            ),
            custom_action_dist="beta_dist",
        )

    elif args.model_arch == "GAT":
        policy_model_config = dict(
            custom_model="actor_gat_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=3,
                num_heads=2,
            ),
        )
        q_model_config = dict(
            custom_model="q_gat_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=3,
                num_heads=2,
            ),
        )
        ppo_model_config = dict(
            custom_model="gat_policy_net",
            custom_model_config=dict(
                hidden_dim=64,
                num_layers=3,
                num_heads=2,
            ),
            custom_action_dist="beta_dist",
        )

    elif args.model_arch == "FeaSt":
        ppo_model_config = dict(
            custom_model="feast_policy_net",
            custom_model_config=dict(
                hidden_dim=64,
                num_layers=3,
                num_heads=2,
            ),
            custom_action_dist="beta_dist",
        )

    elif args.model_arch == "MLP":
        policy_model_config = dict(
            custom_model="actor_mlp_net",
            custom_model_config=dict(
                hidden_dim=256,
                num_layers=3,
            ),
        )
        q_model_config = dict(
            custom_model="q_mlp_net",
            custom_model_config=dict(
                hidden_dim=32,
                num_layers=4,
            ),
        )
        ppo_model_config = dict(
            fcnet_hiddens=[128, 128, 128],
            fcnet_activation='relu',
            # free_log_std=True,
            custom_action_dist="beta_dist",
        )

    # agent config
    if args.rl_algo == "PPO":
        # Each policy can have a different configuration (including custom model).
        def gen_policy(i):
            custom_policy_config = dict(
                custom_model=f"feast_policy_{i}",
                custom_model_config=dict(
                    hidden_dim=64,
                    num_layers=3,
                    num_heads=2,
                ),
                custom_action_dist="beta_dist",
            )
            config = PPOConfig.overrides(
                model=custom_policy_config, 
                gamma=0.95,
            )

            return PolicySpec(config=config)

        # Setup PPO with an ensemble of `num_policies` different policies. args.num_policies
        policies = {f"policy_{i}": gen_policy(i) for i in range(2)}
        policy_ids = list(policies.keys())

        def policy_mapping_fn(agent_id, episode, worker, **kwargs):
            pol_id  = {"room_01": policy_ids[0], "room_02": policy_ids[1]}[agent_id]
            return pol_id

        config = (  
            PPOConfig()
            .environment(
                env=CellularMassingEnv,
                env_config=env_config,
                observation_space=env.observation_space,
                action_space=env.action_space,
                # normalize_actions=False,
                disable_env_checking=True,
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
            .multi_agent(
                policies=policies,
                policy_mapping_fn=policy_mapping_fn,
            )
            .training(
                _enable_learner_api=False,
                # model=ppo_model_config,
                gamma=0.95,
                train_batch_size=4000,
                lr=0.00019624377830090747, 
                # lr_schedule=[
                #     [0, 3e-4],
                #     [1e6, 3e-5],
                #     [2e6, 3e-6],
                #     [3e6, 3e-7],
                # ],
                use_critic=True,
                use_gae=True,
                lambda_=0.9307073864296117, 
                use_kl_loss=True,
                kl_coeff=0.8,
                kl_target=0.02377227348730773, 
                sgd_minibatch_size=256, 
                num_sgd_iter=18, 
                shuffle_sequences=True,
                vf_loss_coeff=0.8478097343725098,
                entropy_coeff=0.0012870531593956779, 
                clip_param=0.3,
                vf_clip_param=10.0,
                grad_clip=None,  # None, 0.1, 0.2, 0.3, 0.4,
                grad_clip_by='value',  # 'global_norm', # 'norm',  # 'value', 'norm', 'global_norm'
            )
        ) 

    elif args.rl_algo == "SAC":
        if args.use_her:
            config = (
                SACConfig()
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
                    policy_model_config=policy_model_config,
                    q_model_config=q_model_config,
                    lr=3.76328e-07,
                    gamma=0.99,
                    train_batch_size=128,
                    num_steps_sampled_before_learning_starts = 8000,
                    twin_q=True,
                    tau=0.0987842,
                    initial_alpha=0.2,  # 1.0
                    target_entropy='auto',
                    n_step=2,  # 8
                    store_buffer_in_checkpoints=False,
                    replay_buffer_config={
                        "_enable_replay_buffer_api": True,
                        "type": "MultiAgentPrioritizedReplayBuffer",
                        "capacity": int(1e5),
                        # If True prioritized replay buffer will be used.
                        "prioritized_replay": False,
                        "prioritized_replay_alpha": 0.7,
                        "prioritized_replay_beta": 0.7,
                        "prioritized_replay_eps": 1.52244e-07,
                        # Whether to compute priorities already on the remote worker side.
                        "worker_side_prioritization": False,
                    },
                    # replay_buffer_config={
                    #     "_enable_replay_buffer_api": True,
                    #     "type": MultiAgentHindsightReplayBuffer,
                    #     "capacity": int(1e5),
                    #     # hindsight replay buffer arguments
                    #     "storage_unit": "episodes",  # 'timesteps', 'sequences', 'episodes'
                    #     "n_sampled_goal": 4,  # number of virtual hindsight trajectories
                    #     "goal_selection_strategy": "future",  # 'episode', 'final', 'future'
                    #     "goal_dim": env.goal_out_dim,  # goal vector dimension
                    #     "action_dim": env.action_dim,  # action vector dimension
                    # },
                    training_intensity=None,
                    clip_actions=False,
                    grad_clip=None,
                    optimization_config={
                        "actor_learning_rate": 1.00618e-04,
                        "critic_learning_rate": 7.35025e-06,
                        "entropy_learning_rate": 1.57422e-03,
                    },
                    target_network_update_freq=0,
                    _deterministic_loss=False,
                    _use_beta_distribution=False,
                )
            )
        else:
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
                    policy_model_config=policy_model_config,
                    q_model_config=q_model_config,
                    lr=3.76328e-07,
                    gamma=0.99,
                    train_batch_size=128,
                    num_steps_sampled_before_learning_starts = 8000,
                    twin_q=True,
                    tau=0.0987842,
                    initial_alpha=0.9, # 0.2
                    target_entropy='auto',
                    n_step=2,  # 8
                    store_buffer_in_checkpoints=False,
                    replay_buffer_config={
                        "_enable_replay_buffer_api": True,
                        "type": "MultiAgentPrioritizedReplayBuffer",
                        "capacity": int(1e5),
                        # If True prioritized replay buffer will be used.
                        "prioritized_replay": False,
                        "prioritized_replay_alpha": 0.7,
                        "prioritized_replay_beta": 0.7,
                        "prioritized_replay_eps": 1.52244e-07,
                        # Whether to compute priorities already on the remote worker side.
                        "worker_side_prioritization": False,
                    },
                    training_intensity=None,
                    clip_actions=False,
                    grad_clip=None,
                    optimization_config={
                        "actor_learning_rate": 1.00618e-04,
                        "critic_learning_rate": 7.35025e-06,
                        "entropy_learning_rate": 1.57422e-03,
                    },
                    target_network_update_freq=0,
                    _deterministic_loss=False,
                    _use_beta_distribution=False,
                )
            )

    else:
        raise ValueError(f"{args.rl_algo} is not among the supported RL algorithms. Please enter a different algorithm name.")


    tune.run(
        args.rl_algo,
        name=args.run_id,
        # to specify num of timesteps "timesteps_total": args.training_timesteps
        # training budget  specify num episodes "episodes_total": 100
        stop={"training_iteration": args.training_iterations},  
        checkpoint_freq=args.train_log_eps_freq,  # logging frequency
        # storage_path="./",
        config=config,  # algorithm config
        # callbacks=[
        #     MLflowLoggerCallback(
        #             tracking_uri=args.tracking_uri,
        #             experiment_name=args.run_id,
        #             save_artifact=True,
        #         )
        # ],
        verbose=1,  #0 = silent, 1 = only status updates, 2 = status and brief results, 3 = status and detailed results.
    )

    # pbar = tqdm(range(args.training_iterations), desc="Training")  # set progress bar
    # for i in pbar:
    #     result = agent.train()

    #     if i % 5 == 0:
    #         pbar.write(pretty_print(result))  # display checkpoint result
    #         checkpoint_dir = agent.save(log_dir)  # save checkpoint
    #         pbar.write(f"Checkpoint saved in directory {checkpoint_dir}")

    # ray.shutdown()


if __name__ == '__main__':
    args = parse_arguments()
    train_agent(args)