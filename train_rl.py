import os
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import datetime
import json
import shutil
import multiprocessing
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from env import BuildingMassingEnv
from utils import get_experiment_path

# Configure logging
logging.basicConfig(level=logging.INFO, format='- %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Default environment configuration
DEFAULT_ENV_CONFIG = {
    "NUM_OF_FLOORS": 8,
    "NUM_OF_ROWS": 10,
    "NUM_OF_COLUMNS": 10,
    "MAX_STEPS": 800,
}

def get_timestamp():
    """Get current timestamp in a readable format for folders and files."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def create_log_structure(experiment_name, continue_training=False, log_dir=None):
    """
    Create an organized logging directory structure with timestamps.

    Args:
        experiment_name: Base name for the experiment
        continue_training: Whether this is continuing a previous experiment
        log_dir: Existing log directory if continuing training

    Returns:
        Dictionary containing paths to the various log directories
    """
    timestamp = get_timestamp()

    if continue_training and log_dir:
        # If continuing training, create a new run folder within existing experiment
        base_dir = log_dir
        run_dir = os.path.join(base_dir, f"run_{timestamp}")

        # Read metadata if exists
        metadata_path = os.path.join(base_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            run_count = metadata.get("run_count", 0) + 1
        else:
            run_count = 1
            metadata = {"experiment_name": experiment_name, "created_at": timestamp}

        # Update metadata
        metadata["run_count"] = run_count
        metadata["last_run"] = timestamp

        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    else:
        # Create a new experiment with timestamp
        experiment_dir = f"{timestamp}-{experiment_name}"
        base_dir = os.path.join("./logs", experiment_dir)
        run_dir = os.path.join(base_dir, "run_initial")

        # Create metadata file
        metadata = {
            "experiment_name": experiment_name,
            "created_at": timestamp,
            "run_count": 1,
            "last_run": timestamp
        }

        os.makedirs(base_dir, exist_ok=True)
        with open(os.path.join(base_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)

    # Create directory structure
    os.makedirs(run_dir, exist_ok=True)

    # Create subdirectories
    logs_dir = os.path.join(run_dir, "logs")
    models_dir = os.path.join(run_dir, "models")
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    best_models_dir = os.path.join(run_dir, "best_models")

    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(best_models_dir, exist_ok=True)

    # Configure file handler for logging to a file
    file_handler = logging.FileHandler(os.path.join(logs_dir, "training.log"))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    logger.info(f"Created log structure at {base_dir}")

    # Return paths dictionary
    return {
        "base_dir": base_dir,
        "run_dir": run_dir,
        "logs_dir": logs_dir,
        "models_dir": models_dir,
        "checkpoints_dir": checkpoints_dir,
        "best_models_dir": best_models_dir,
        "timestamp": timestamp
    }

def make_env_creator(env_config, log_dir=None, rank=0):
    """
    Creates a function that returns an environment instance.
    """
    def _init():
        env = BuildingMassingEnv(env_config)
        # Pass the log directory to Monitor, not a specific file.
        # This allows each process to create its own monitor file.
        if log_dir:
            monitor_path = os.path.join(log_dir, f"{rank}")
            env = Monitor(env, monitor_path)
        return env
    return _init

def make_env(env_type: str, log_dir: Optional[str] = None, env_config: Dict[str, Any] = None, n_envs: int = 1) -> Any:
    """
    Create and configure the environment based on the specified type.

    Args:
        env_type: Type of environment to create ("train", "eval", or "test")
        log_dir: Directory for logging
        env_config: Configuration parameters for the environment
        n_envs: Number of parallel environments for training

    Returns:
        Configured environment
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    if env_type == "train":
        logger.info(f"Creating training environment with {n_envs} processes")
        if n_envs > 1:
            env = SubprocVecEnv([make_env_creator(env_config, log_dir, i) for i in range(n_envs)])
        else:
            env = DummyVecEnv([make_env_creator(env_config, log_dir, 0)])
        # Uncomment if you want to normalize observations/rewards
        # env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        return env

    elif env_type == "eval":
        logger.info("Creating evaluation environment")
        # For evaluation, we typically use a single environment and wrap it with a Monitor
        def _init_eval():
            env = BuildingMassingEnv(env_config)
            env = Monitor(env)  # Wrap with Monitor for accurate evaluation
            return env

        # When using SubprocVecEnv for training (n_envs > 1), use it for eval too to avoid warnings.
        if n_envs > 1:
            env = SubprocVecEnv([_init_eval])
        else:
            env = DummyVecEnv([_init_eval])
        # Uncomment if normalizing the training environment
        # env = VecNormalize(env, training=False, norm_obs=True, norm_reward=False)
        return env

    elif env_type == "test":
        logger.info("Creating test environment")
        return BuildingMassingEnv(env_config)

    return BuildingMassingEnv(env_config)

class SaveBestModelCallback(EvalCallback):
    """Custom callback for saving best models with timestamps to prevent overwriting."""

    def __init__(self, eval_env, best_models_dir, log_dir, eval_freq=5000,
                 n_eval_episodes=5, deterministic=False, verbose=1):
        super().__init__(
            eval_env=eval_env,
            best_model_save_path=best_models_dir,
            log_path=log_dir,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=deterministic,
            verbose=verbose
        )
        self.best_models_dir = best_models_dir
        self.best_mean_reward = -float('inf')
        self.best_model_path = None

    def _on_step(self):
        # Call parent class method that performs evaluation
        result = super()._on_step()

        # If evaluation has been performed and reward improved
        if self.evaluations_timesteps and self.best_model_path:
            # Copy the best model to a timestamped file to preserve history
            if self.last_mean_reward > self.best_mean_reward:
                self.best_mean_reward = self.last_mean_reward
                timestamp = get_timestamp()
                ts_best_model_path = os.path.join(
                    self.best_models_dir,
                    f"best_model_{timestamp}_reward_{self.best_mean_reward:.2f}.zip"
                )
                if os.path.exists(self.best_model_path):
                    shutil.copy2(self.best_model_path, ts_best_model_path)
                    logger.info(f"New best model saved to {ts_best_model_path} with reward {self.best_mean_reward:.2f}")

        return result

def train(experiment_name: str, continue_training: bool = False, model_path: Optional[str] = None,
          base_log_dir: Optional[str] = None, total_timesteps: int = 1_000_000,
          env_config: Dict[str, Any] = None, n_envs: int = 1) -> None:
    """
    Train a PPO model with improved logging and model saving.

    Args:
        experiment_name: Name of the experiment
        continue_training: Whether to continue training from a saved model
        model_path: Path to the saved model if continue_training is True
        base_log_dir: Base directory for logs if continue_training is True
        total_timesteps: Total number of timesteps to train for
        env_config: Configuration for the environment
        n_envs: Number of parallel environments
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    # Create organized log structure
    log_paths = create_log_structure(experiment_name, continue_training, base_log_dir)

    # Save environment config
    with open(os.path.join(log_paths['run_dir'], "env_config.json"), 'w') as f:
        json.dump(env_config, f, indent=2)

    # Create environments for training and evaluation
    train_env = make_env("train", log_paths['logs_dir'], env_config, n_envs=n_envs)
    eval_env = make_env("eval", None, env_config, n_envs=n_envs)

    # Set up callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=log_paths['checkpoints_dir'],
        name_prefix=f"ppo_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    best_model_callback = SaveBestModelCallback(
        eval_env=eval_env,
        best_models_dir=log_paths['best_models_dir'],
        log_dir=log_paths['logs_dir'],
        eval_freq=5_000,
        n_eval_episodes=5,
        deterministic=False
    )

    callback = CallbackList([checkpoint_callback, best_model_callback])

    try:
        if continue_training and model_path:
            logger.info(f"Continuing training from model: {model_path}")
            model = PPO.load(model_path)
            model.set_env(train_env)
            # Get the number of timesteps already trained
            n_timesteps = model.num_timesteps
            logger.info(f"Resuming from {n_timesteps} timesteps")
        else:
            logger.info("Starting new training run")
            model = PPO(
                "MlpPolicy",
                train_env,
                # learning_rate=0.0001944885765146919,
                # n_steps=2048,
                # batch_size=64,
                # n_epochs=7,
                # gamma=0.9319124936358779,
                # gae_lambda=0.9297532043940351,
                # clip_range=0.3777866340272053,
                # vf_coef=0.4508595022094132,
                # ent_coef=0.0005935894798099321,
                # policy_kwargs=dict(activation_fn=torch.nn.Tanh, net_arch=[64, 64]),
                verbose=0,
                tensorboard_log=log_paths['logs_dir']
            )
            n_timesteps = 0

        # Create a unique run ID for TensorBoard
        run_id = f"run_{log_paths['timestamp']}"

        logger.info(f"Starting training for {total_timesteps} timesteps")
        logger.info(f"Environment config: {env_config}")

        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True,
            reset_num_timesteps=False,  # This ensures we continue from previous timesteps
            tb_log_name=run_id  # This creates a new line in TensorBoard
        )

        # Save the final model with timestamp
        final_model_path = os.path.join(log_paths['models_dir'], f"final_model_{get_timestamp()}.zip")
        logger.info(f"Saving final model to {final_model_path}")
        model.save(final_model_path)

        # Create a symbolic link or copy to "latest_model.zip" for convenience
        latest_model_path = os.path.join(log_paths['base_dir'], "latest_model.zip")
        if os.path.exists(latest_model_path):
            os.remove(latest_model_path)

        shutil.copy2(final_model_path, latest_model_path)
        logger.info(f"Created latest model link at {latest_model_path}")

        # Save the normalized environment if using VecNormalize
        # if isinstance(train_env, VecNormalize):
        #     norm_path = os.path.join(log_paths['models_dir'], f"vec_normalize_{get_timestamp()}.pkl")
        #     train_env.save(norm_path)
        #     latest_norm_path = os.path.join(log_paths['base_dir'], "latest_vec_normalize.pkl")
        #     if os.path.exists(latest_norm_path):
        #         os.remove(latest_norm_path)
        #     shutil.copy2(norm_path, latest_norm_path)

    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise

    return log_paths['base_dir']

def list_available_models(experiment_path):
    """List all available models in an experiment directory."""
    models = []

    # Check for latest model
    latest_model = os.path.join(experiment_path, "latest_model.zip")
    if os.path.exists(latest_model):
        models.append(("latest", latest_model))

    # Find all runs
    runs = [d for d in os.listdir(experiment_path) if d.startswith("run_") and
            os.path.isdir(os.path.join(experiment_path, d))]

    for run in runs:
        run_path = os.path.join(experiment_path, run)

        # Check for final models
        models_dir = os.path.join(run_path, "models")
        if os.path.exists(models_dir):
            final_models = [f for f in os.listdir(models_dir) if f.startswith("final_model_") and f.endswith(".zip")]
            for model in final_models:
                models.append((f"{run}/{model}", os.path.join(models_dir, model)))

        # Check for best models
        best_models_dir = os.path.join(run_path, "best_models")
        if os.path.exists(best_models_dir):
            best_models = [f for f in os.listdir(best_models_dir) if f.startswith("best_model") and f.endswith(".zip")]
            for model in best_models:
                models.append((f"{run}/{model}", os.path.join(best_models_dir, model)))

        # Check for checkpoints
        checkpoints_dir = os.path.join(run_path, "checkpoints")
        if os.path.exists(checkpoints_dir):
            checkpoints = [f for f in os.listdir(checkpoints_dir) if f.endswith(".zip")]
            for checkpoint in checkpoints:
                models.append((f"{run}/{checkpoint}", os.path.join(checkpoints_dir, checkpoint)))

    return models

def select_model_from_experiment(experiment_path):
    """Let the user select a model from the available models in an experiment."""
    models = list_available_models(experiment_path)

    if not models:
        logger.error(f"No models found in {experiment_path}")
        return None

    logger.info("Available models:")
    # Sort models by name
    sorted_models = sorted(models, key=lambda x: x[0])
    for i, (name, _) in enumerate(sorted_models):
        logger.info(f"{i+1}. {name}")

    while True:
        try:
            choice = int(input("Enter the number of the model to use (or 0 to exit): "))
            if choice == 0:
                return None
            if 1 <= choice <= len(sorted_models):
                _, model_path = sorted_models[choice-1]
                return model_path
            logger.warning("Invalid choice. Please try again.")
        except ValueError:
            logger.warning("Please enter a valid number.")

def test(experiment_path: str, env_config: Dict[str, Any] = None, save_path: Optional[str] = None, model_path: Optional[str] = None, angle: str = 'isometric') -> None:
    """
    Test a trained model.

    Args:
        experiment_path: Path to the experiment directory
        env_config: Configuration for the environment
        save_path: Path to save test result image
        angle: Angle for rendering ('isometric' or 'topView')
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    test_env = make_env("test", None, env_config)

    # If you're using VecNormalize, uncomment these lines:
    # vec_normalize_path = os.path.join(experiment_path, "latest_vec_normalize.pkl")
    # if os.path.exists(vec_normalize_path):
    #     test_env = VecNormalize.load(vec_normalize_path, test_env)
    #     test_env.training = False
    #     test_env.norm_reward = False

    try:
        if model_path:
            logger.info(f"Loading model from {model_path}")
            model = PPO.load(model_path)
        else:
            model_path = select_model_from_experiment(experiment_path)
            if not model_path:
                logger.warning("No model selected, exiting.")
                return

            if not os.path.exists(model_path):
                logger.error(f"Model not found at {model_path}")
                return

            logger.info(f"Loading model from {model_path}")
            model = PPO.load(model_path)

        obs, _ = test_env.reset()
        episode_reward = 0
        terminated = False
        truncated = False

        step_count = 0

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, _ = test_env.step(action)
            episode_reward += reward

            if save_path is None:
                test_env.render('human')

            if save_path is not None:
                step_count += 1
                test_env.render('rgb_array', save_path=save_path + f"_{step_count}.png", angle=angle)

            logger.info(f"Step reward: {reward:2f}, Episode reward: {episode_reward:2f}")

        if save_path is not None:
            test_env.render('rgb_array', save_path=save_path, angle=angle)
            logger.info(f"Saved test result image to {save_path}")

        logger.info(f"Episode finished with total reward: {episode_reward:2f}")

    except Exception as e:
        logger.error(f"Error during testing: {e}")
    finally:
        test_env.close()

def random_agent(env_config: Dict[str, Any] = None) -> None:
    """
    Run a random agent to test the environment.

    Args:
        env_config: Configuration for the environment
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    test_env = make_env("test", None, env_config)

    try:
        obs, _ = test_env.reset()
        episode_reward = 0
        terminated = False
        truncated = False

        step_count = 0

        while not (terminated or truncated):
            action = test_env.action_space.sample()
            obs, reward, terminated, truncated, _ = test_env.step(action)
            episode_reward += reward

            step_count += 1

            # test_env.render('human')

            # time.sleep(0.001)
            logger.info(f"Step reward: {reward:.4f} \t| Episode reward: {episode_reward:.4f}")
            logger.info(f"Step count: {step_count}")
            # input("Press Enter to continue...")
            test_env.render('rgb_array', save_path='random_tests/random' + f'_{step_count}.png', angle='topView')

        test_env.render('rgb_array', save_path='random_' + get_timestamp() + '.png', angle='topView')


        logger.info(f"Episode finished with total reward: {episode_reward:.1f}")

    except Exception as e:
        logger.error(f"Error during random agent run: {e}")
    finally:
        test_env.close()

def evaluate_model(model_path: str, num_episodes: int = 10,
                  env_config: Dict[str, Any] = None) -> float:
    """
    Evaluate a model over multiple episodes.

    Args:
        model_path: Path to the saved model
        num_episodes: Number of episodes to evaluate over
        env_config: Configuration for the environment

    Returns:
        Mean reward over the episodes
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    eval_env = make_env("test", None, env_config)

    try:
        logger.info(f"Loading model from {model_path}")
        model = PPO.load(model_path)

        total_rewards = []

        for episode in range(num_episodes):
            obs, _ = eval_env.reset()
            episode_reward = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                episode_reward += reward

            total_rewards.append(episode_reward)
            logger.info(f"Episode {episode+1}/{num_episodes} - Reward: {episode_reward:.2f}")

        mean_reward = sum(total_rewards) / len(total_rewards)
        logger.info(f"Evaluation - Mean Reward: {mean_reward:.2f}")

        return mean_reward

    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        return float('nan')

    finally:
        eval_env.close()

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Building Massing RL Training')

    parser.add_argument('--mode', type=str, default=None,
                        choices=['train', 'test', 'random', 'evaluate'],
                        help='Mode to run: train, test, random, or evaluate')

    parser.add_argument('--continue_training', action='store_true',
                        help='Continue training from a saved model')

    parser.add_argument('--timesteps', type=int, default=None,
                        help='Total timesteps to train for')

    parser.add_argument('--floors', type=int, default=None,
                        help='Number of floors in the building')

    parser.add_argument('--rows', type=int, default=None,
                        help='Number of rows in the grid')

    parser.add_argument('--columns', type=int, default=None,
                        help='Number of columns in the grid')

    parser.add_argument('--max_steps', type=int, default=None,
                        help='Maximum steps per episode')

    parser.add_argument('--num_episodes', type=int, default=None,
                        help='Number of episodes for evaluation')

    parser.add_argument('--n_envs', type=int, default=None,
                        help='Number of parallel environments for training')

    return parser.parse_args()

def get_user_input(prompt, default=None, options=None, value_type=str):
    """Get user input with a default value if provided."""
    if default is not None:
        prompt = f"{prompt} [default: {default}]: "
    else:
        prompt = f"{prompt}: "

    while True:
        user_input = input(prompt)

        # Use default if user didn't enter anything
        if not user_input and default is not None:
            return default

        # Validate input is not empty
        if not user_input:
            print("Input cannot be empty. Please try again.")
            continue

        # Validate against options if provided
        if options and user_input not in options:
            print(f"Input must be one of: {', '.join(options)}")
            continue

        # Convert to required type
        try:
            return value_type(user_input)
        except ValueError:
            print(f"Input must be a valid {value_type.__name__}. Please try again.")

if __name__ == "__main__":
    # Parse command line arguments
    args = parse_args()

    # Determine mode (command line or user input)
    if args.mode is None:
        mode_options = {
            '1': 'train',
            '2': 'test',
            '3': 'random',
            '4': 'evaluate'
        }
        print("Select mode:")
        for key, value in mode_options.items():
            print(f"{key} - {value}")
        mode_choice = get_user_input("Enter choice", options=mode_options.keys())
        mode = mode_options[mode_choice]
    else:
        mode = args.mode

    # Get environment config from arguments or user input
    floors = args.floors if args.floors is not None else get_user_input("Enter number of floors", DEFAULT_ENV_CONFIG["NUM_OF_FLOORS"], value_type=int)
    rows = args.rows if args.rows is not None else get_user_input("Enter number of rows", DEFAULT_ENV_CONFIG["NUM_OF_ROWS"], value_type=int)
    columns = args.columns if args.columns is not None else get_user_input("Enter number of columns", DEFAULT_ENV_CONFIG["NUM_OF_COLUMNS"], value_type=int)
    max_steps = args.max_steps if args.max_steps is not None else get_user_input("Enter maximum steps per episode", DEFAULT_ENV_CONFIG["MAX_STEPS"], value_type=int)

    env_config = {
        "NUM_OF_FLOORS": floors,
        "NUM_OF_ROWS": rows,
        "NUM_OF_COLUMNS": columns,
        "MAX_STEPS": max_steps,
    }

    # Check the environment
    env = BuildingMassingEnv(env_config)
    check_env(env, warn=True)

    if mode == 'train':
        continue_training = args.continue_training
        if not continue_training:
            continue_training = get_user_input("Continue training from a previous model? (y/n)", "n").lower() == 'y'

        if continue_training:
            experiment_path = get_experiment_path()
            model_path = select_model_from_experiment(experiment_path)
            if not model_path:
                logger.warning("No model selected, exiting.")
                exit(1)
        else:
            experiment_name = get_user_input("Enter a name for this experiment")
            experiment_path = None
            model_path = None

        # Get timesteps if not provided as argument
        total_timesteps = args.timesteps if args.timesteps is not None else get_user_input("Enter total timesteps for training", 1_000_000, value_type=int)

        # Get number of environments
        default_n_envs = max(1, multiprocessing.cpu_count() // 2)
        n_envs = args.n_envs if args.n_envs is not None else get_user_input("Enter number of parallel environments", default_n_envs, value_type=int)

        # Train with new structure
        if continue_training:
            new_experiment_path = train(
                experiment_name=os.path.basename(experiment_path),
                continue_training=True,
                model_path=model_path,
                base_log_dir=experiment_path,
                total_timesteps=total_timesteps,
                env_config=env_config,
                n_envs=n_envs
            )
        else:
            new_experiment_path = train(
                experiment_name=experiment_name,
                continue_training=False,
                total_timesteps=total_timesteps,
                env_config=env_config,
                n_envs=n_envs
            )

        logger.info(f"Training completed. Results saved to {new_experiment_path}")

    elif mode == 'test':
        experiment_path = get_experiment_path()
        should_save = get_user_input("Save test result image? (y/n)", "n").lower() == 'y'
        if should_save:
            save_path = experiment_path + "/test_results"

            # Ask for angle before num_episodes
            angle_options = ['i', 't']
            angle_input = get_user_input("Select angle for rendering (isometric (i) / topView (t))", default="t", options=angle_options)

            # Map shortcuts to full names
            angle_mapping = {
                'i': 'isometric',
                't': 'topView'
            }
            angle = angle_mapping[angle_input]

            num_episodes = get_user_input("How many episodes to run and save?", 1, value_type=int)
            os.makedirs(save_path, exist_ok=True)
            timestamp = get_timestamp()

            # Ask user if they want to test all models or select a specific one
            test_all_options = ['a', 's']
            test_all_input = get_user_input("Test all available models (a) or select a specific model (s)?", default="s", options=test_all_options)

            if test_all_input == 'a':
                # Get all available models
                models = list_available_models(experiment_path)
                if not models:
                    logger.warning("No models found in experiment, exiting.")
                    exit(1)

                logger.info(f"Found {len(models)} models to test")

                # Test all available models
                for model_name, model_path in models:
                    logger.info(f"Testing model: {model_name}")

                    for episode in range(num_episodes):
                        logger.info(f"Starting episode {episode + 1}/{num_episodes} for model {model_name}")

                        # Clean up model name for filename
                        clean_model_name = model_name.replace('/', '_').replace('ppo_checkpoint_', '').replace('_steps', '')
                        episode_save_path = f"{save_path}/{timestamp}_{clean_model_name}_episode_{episode + 1}.png"
                        test(experiment_path, env_config=env_config, save_path=episode_save_path, model_path=model_path, angle=angle)
            else:
                # Select a specific model
                model_path = select_model_from_experiment(experiment_path)
                if not model_path:
                    logger.warning("No model selected, exiting.")
                    exit(1)

                for episode in range(num_episodes):
                    logger.info(f"Starting episode {episode + 1}/{num_episodes}")

                    model_name = model_path.split('/')[-1].split('.')[0].replace('ppo_checkpoint_', '').replace('_steps', '')
                    episode_save_path = f"{save_path}/{timestamp}_{model_name}_episode_{episode + 1}_"
                    test(experiment_path, env_config=env_config, save_path=episode_save_path, model_path=model_path, angle=angle)
        else:
            # For interactive mode without saving, still select one model to avoid too much output
            model_path = select_model_from_experiment(experiment_path)
            if not model_path:
                logger.warning("No model selected, exiting.")
                exit(1)
            test(experiment_path, env_config=env_config, save_path=None, model_path=model_path)

    elif mode == 'random':
        # for run in range(10):
        random_agent(env_config=env_config)

    elif mode == 'evaluate':
        experiment_path = get_experiment_path()
        model_path = select_model_from_experiment(experiment_path)
        if not model_path:
            logger.warning("No model selected, exiting.")
            exit(1)

        # Get num_episodes if not provided as argument
        num_episodes = args.num_episodes if args.num_episodes is not None else get_user_input("Enter number of episodes to evaluate", 10, value_type=int)

        evaluate_model(model_path, num_episodes, env_config=env_config)



# mkdir -p isometric_images && find . -name "isometric.png" -exec sh -c 'cp "$1" "isometric_images/$(basename "$(dirname "$1")")_isometric.png"' _ {} \;