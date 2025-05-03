import os
from stable_baselines3 import PPO
from env import BuildingMassingEnv
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
import time
from utils import get_experiment_path

env_config = {
    "NUM_OF_FLOORS": 1,
    "NUM_OF_ROWS": 20,
    "NUM_OF_COLUMNS": 20,
    "MAX_STEPS": 400,
}

def make_env(type):
    env = BuildingMassingEnv(env_config)

    if type == "train":
        print("Training environment")
        env = Monitor(env, os.path.join(LOG_DIR, "logs"))
        env = DummyVecEnv([lambda: env])
        # env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=100)
        return env
    elif type == "eval":
        print("Eval environment")
        env = DummyVecEnv([lambda: env])
        # env = VecNormalize(env, training=False, norm_obs=True, norm_reward=False)
        return env
    # env = DummyVecEnv([lambda: env])
    return env

def train(continue_training=False, model_path=None):
    train_env = make_env("train")
    eval_env = make_env("eval")

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(LOG_DIR, "best_model"),
        log_path=os.path.join(LOG_DIR, "logs"),
        eval_freq=5_000,
        n_eval_episodes=5,
        deterministic=False,
        render=False
    )

    if continue_training and model_path:
        print(f"Continuing training from model: {model_path}")
        model = PPO.load(model_path)
        model.set_env(train_env)
        # Get the number of timesteps already trained
        n_timesteps = model.num_timesteps
        print(f"Resuming from {n_timesteps} timesteps")
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=0,
            tensorboard_log=os.path.join(LOG_DIR, "logs"),
        )
        n_timesteps = 0

    # Create a unique run ID for TensorBoard
    run_id = f"run_{int(time.time())}"
    tensorboard_log = os.path.join(LOG_DIR, "logs", run_id)
    os.makedirs(tensorboard_log, exist_ok=True)

    model.learn(
        total_timesteps=1_000_000,
        callback=eval_callback,
        progress_bar=True,
        reset_num_timesteps=False,  # This ensures we continue from previous timesteps
        tb_log_name=run_id  # This creates a new line in TensorBoard
    )

    model.save(os.path.join(LOG_DIR, "last_model.zip"))
    # train_env.save(os.path.join(LOG_DIR, "vec_normalize.pkl"))

def test(log_dir):
    test_env = make_env("test")
    # test_env = VecNormalize.load(os.path.join(log_dir, "vec_normalize.pkl"), test_env)
    # test_env.training = False

    model_type = input("Enter model type \n 1 - best model \n 2 - last model \n -> ")
    if model_type == "1":
        print("Best model")
        model_path = os.path.join(log_dir, "best_model", "best_model.zip")
    elif model_type == "2":
        print("Last model")
        model_path = os.path.join(log_dir, "last_model.zip")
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
        # time.sleep(0.001)
        print(f"Step reward: {reward:2f}, Episode reward: {episode_reward:2f}")
        # input("Press Enter to continue...")
    print(f"Episode finished with total reward: {episode_reward:2f}")
    test_env.close()

def random():
    test_env = make_env("test")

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
        print(f"Step reward: {reward:.1f} \t| Episode reward: {episode_reward:.1f}")
        input("Press Enter to continue...")
    print(f"Episode finished with total reward: {episode_reward:.1f}\n\n")
    test_env.close()


if __name__ == "__main__":
    # Check the environment
    # env = BuildingMassingEnv(env_config)
    # check_env(env, warn=True)

    mode = input("Enter mode \n 1 - train \n 2 - test \n 3 - random \n -> ")

    if mode == "3":
        print("Random mode")
        random()

    else:
        if mode == "1":
            continue_training = input("Do you want to continue training from a previous model? (y/n): ").lower() == 'y'

            if continue_training:
                experiment_path = get_experiment_path()
                model_type = input("Enter model type \n 1 - best model \n 2 - last model \n -> ")
                if model_type == "1":
                    model_path = os.path.join(experiment_path, "best_model", "best_model.zip")
                elif model_type == "2":
                    model_path = os.path.join(experiment_path, "last_model.zip")
                LOG_DIR = experiment_path
            else:
                id = input("Enter the name of experiment to start training: ")
                LOG_DIR = "./logs/" + id
                os.makedirs(LOG_DIR, exist_ok=True)
                model_path = None

            print("Training mode")
            train(continue_training=continue_training, model_path=model_path)
        elif mode == "2":
            experiment_path = get_experiment_path()
            print("Testing mode")
            test(experiment_path)