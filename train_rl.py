import os
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from env import BuildingMassingEnv
from utils import get_experiment_path

# Configure logging
logging.basicConfig(level=logging.INFO,
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Default environment configuration
DEFAULT_ENV_CONFIG = {
    "NUM_OF_FLOORS": 1,
    "NUM_OF_ROWS": 20,
    "NUM_OF_COLUMNS": 20,
    "MAX_STEPS": 400,
}

# Default PPO hyperparameters
DEFAULT_PPO_PARAMS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
}

def make_env(env_type: str, log_dir: Optional[str] = None, env_config: Dict[str, Any] = None) -> Any:
    """
    Create and configure the environment based on the specified type.

    Args:
        env_type: Type of environment to create ("train", "eval", or "test")
        log_dir: Directory for logging
        env_config: Configuration parameters for the environment

    Returns:
        Configured environment
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    env = BuildingMassingEnv(env_config)

    if env_type == "train":
        logger.info("Creating training environment")
        if log_dir:
            log_path = os.path.join(log_dir, "logs")
            os.makedirs(log_path, exist_ok=True)
            env = Monitor(env, log_path)
        env = DummyVecEnv([lambda: env])
        # Uncomment if you want to normalize observations/rewards
        # env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        return env

    elif env_type == "eval":
        logger.info("Creating evaluation environment")
        env = DummyVecEnv([lambda: env])
        # Uncomment if normalizing the training environment
        # env = VecNormalize(env, training=False, norm_obs=True, norm_reward=False)
        return env

    elif env_type == "test":
        logger.info("Creating test environment")
        return env

    return env

def train(log_dir: str, continue_training: bool = False, model_path: Optional[str] = None,
          total_timesteps: int = 1_000_000, env_config: Dict[str, Any] = None,
          ppo_params: Dict[str, Any] = None) -> None:
    """
    Train a PPO model.

    Args:
        log_dir: Directory for logging and saving models
        continue_training: Whether to continue training from a saved model
        model_path: Path to the saved model if continue_training is True
        total_timesteps: Total number of timesteps to train for
        env_config: Configuration for the environment
        ppo_params: Hyperparameters for the PPO algorithm
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    if ppo_params is None:
        ppo_params = DEFAULT_PPO_PARAMS

    # Create the log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Create environments for training and evaluation
    train_env = make_env("train", log_dir, env_config)
    eval_env = make_env("eval", None, env_config)

    # Set up callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=os.path.join(log_dir, "checkpoints"),
        name_prefix="ppo_model",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(log_dir, "best_model"),
        log_path=os.path.join(log_dir, "logs"),
        eval_freq=5_000,
        n_eval_episodes=5,
        deterministic=False,
        render=False
    )

    callback = CallbackList([checkpoint_callback, eval_callback])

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
                verbose=1,
                tensorboard_log=os.path.join(log_dir, "logs"),
                **ppo_params
            )
            n_timesteps = 0

        # Create a unique run ID for TensorBoard
        run_id = f"run_{int(time.time())}"
        tensorboard_log = os.path.join(log_dir, "logs", run_id)
        os.makedirs(tensorboard_log, exist_ok=True)

        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True,
            reset_num_timesteps=False,  # This ensures we continue from previous timesteps
            tb_log_name=run_id  # This creates a new line in TensorBoard
        )

        # Save the final model
        model_save_path = os.path.join(log_dir, "last_model.zip")
        logger.info(f"Saving final model to {model_save_path}")
        model.save(model_save_path)

        # Save the normalized environment if using VecNormalize
        # if isinstance(train_env, VecNormalize):
        #     train_env.save(os.path.join(log_dir, "vec_normalize.pkl"))

    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise

def test(log_dir: str, env_config: Dict[str, Any] = None) -> None:
    """
    Test a trained model.

    Args:
        log_dir: Directory containing the saved model
        env_config: Configuration for the environment
    """
    if env_config is None:
        env_config = DEFAULT_ENV_CONFIG

    test_env = make_env("test", None, env_config)

    # If you're using VecNormalize, uncomment these lines:
    # vec_normalize_path = os.path.join(log_dir, "vec_normalize.pkl")
    # if os.path.exists(vec_normalize_path):
    #     test_env = VecNormalize.load(vec_normalize_path, test_env)
    #     test_env.training = False
    #     test_env.norm_reward = False

    try:
        model_type = input("Enter model type \n 1 - best model \n 2 - last model \n -> ")
        if model_type == "1":
            logger.info("Using best model")
            model_path = os.path.join(log_dir, "best_model", "best_model.zip")
        elif model_type == "2":
            logger.info("Using last model")
            model_path = os.path.join(log_dir, "last_model.zip")
        else:
            logger.warning("Invalid model type, defaulting to last model")
            model_path = os.path.join(log_dir, "last_model.zip")

        if not os.path.exists(model_path):
            logger.error(f"Model not found at {model_path}")
            return

        model = PPO.load(model_path)

        obs, _ = test_env.reset()
        episode_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, _ = test_env.step(action)
            episode_reward += reward

            test_env.render('human')
            logger.info(f"Step reward: {reward:2f}, Episode reward: {episode_reward:2f}")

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

        while not (terminated or truncated):
            action = test_env.action_space.sample()
            obs, reward, terminated, truncated, _ = test_env.step(action)
            episode_reward += reward

            test_env.render('human')
            time.sleep(0.001)
            logger.info(f"Step reward: {reward:.1f} \t| Episode reward: {episode_reward:.1f}")
            input("Press Enter to continue...")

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

    eval_env.close()
    return mean_reward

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

            model_type_options = {'1': 'best model', '2': 'last model'}
            print("Select model type:")
            for key, value in model_type_options.items():
                print(f"{key} - {value}")
            model_type = get_user_input("Enter choice", options=model_type_options.keys())

            if model_type == "1":
                model_path = os.path.join(experiment_path, "best_model", "best_model.zip")
            elif model_type == "2":
                model_path = os.path.join(experiment_path, "last_model.zip")
            else:
                logger.error("Invalid model type")
                exit(1)
            LOG_DIR = experiment_path
        else:
            id = get_user_input("Enter the name of experiment to start training")
            LOG_DIR = "./logs/" + id
            model_path = None

        # Get timesteps if not provided as argument
        total_timesteps = args.timesteps if args.timesteps is not None else get_user_input("Enter total timesteps for training", 1_000_000, value_type=int)

        train(LOG_DIR, continue_training=continue_training, model_path=model_path,
              total_timesteps=total_timesteps, env_config=env_config)

    elif mode == 'test':
        experiment_path = get_experiment_path()
        test(experiment_path, env_config=env_config)

    elif mode == 'random':
        random_agent(env_config=env_config)

    elif mode == 'evaluate':
        experiment_path = get_experiment_path()

        model_type_options = {'1': 'best model', '2': 'last model'}
        print("Select model type:")
        for key, value in model_type_options.items():
            print(f"{key} - {value}")
        model_type = get_user_input("Enter choice", options=model_type_options.keys())

        if model_type == "1":
            model_path = os.path.join(experiment_path, "best_model", "best_model.zip")
        elif model_type == "2":
            model_path = os.path.join(experiment_path, "last_model.zip")
        else:
            logger.error("Invalid model type")
            exit(1)

        # Get num_episodes if not provided as argument
        num_episodes = args.num_episodes if args.num_episodes is not None else get_user_input("Enter number of episodes to evaluate", 10, value_type=int)

        evaluate_model(model_path, num_episodes, env_config=env_config)