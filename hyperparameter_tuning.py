import optuna
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from train_rl import make_env
import os
import multiprocessing
from optuna.visualization import plot_param_importances, plot_optimization_history

# Create directories for saving models and logs
models_dir = "models"
logs_dir = "logs"
plots_dir = "optimization_plots"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

def objective(trial, n_envs=1):
    """Optuna objective function to optimize hyperparameters."""

    # Define the hyperparameter search space
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    n_steps = trial.suggest_categorical("n_steps", [128, 256, 512, 1024, 2048, 4096, 8192])
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256, 512])
    n_epochs = trial.suggest_int("n_epochs", 3, 10)
    gamma = trial.suggest_float("gamma", 0.93, 0.9999)
    gae_lambda = trial.suggest_float("gae_lambda", 0.9, 0.999)
    clip_range = trial.suggest_float("clip_range", 0.1, 0.4)
    vf_coef = trial.suggest_float("vf_coef", 0.1, 1.0)
    ent_coef = trial.suggest_float("ent_coef", 1e-5, 0.01, log=True)

    # Suggest activation function
    activation_fn_name = trial.suggest_categorical("activation_fn", ["tanh", "relu"])
    activation_fn = {"tanh": nn.Tanh, "relu": nn.ReLU}[activation_fn_name]

    # Suggest network architecture
    net_arch = trial.suggest_categorical("net_arch", ["64,64", "128,128", "256,256"])
    net_arch = [int(x) for x in net_arch.split(",")]

    # Combine both into policy_kwargs
    policy_kwargs = dict(
        activation_fn=activation_fn,
        net_arch=net_arch
    )

    # Environment configuration
    DEFAULT_ENV_CONFIG = {
        "NUM_OF_FLOORS": 8,
        "NUM_OF_ROWS": 10,
        "NUM_OF_COLUMNS": 10,
        "MAX_STEPS": 2400,
    }

    env = None
    eval_env = None
    try:
        # Create environments
        env = make_env("train", None, DEFAULT_ENV_CONFIG, n_envs=n_envs)
        eval_env = make_env("eval", None, DEFAULT_ENV_CONFIG, n_envs=n_envs)

        # Create evaluation callback
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=f"{logs_dir + '/tuning'}/8x10x10--2400--1500000--[SEMI_RANDOM]--[TUNING]--{trial.number}",
            log_path=logs_dir + '/tuning/',
            eval_freq=10000,
            deterministic=False,
            render=False
        )

        # Initialize the model with trial hyperparameters
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            policy_kwargs=policy_kwargs,
            vf_coef=vf_coef,
            ent_coef=ent_coef,
            tensorboard_log=logs_dir,
            verbose=0
        )
        # Train the model
        model.learn(
            total_timesteps=1_500_000,  # Reduced timesteps for faster optimization
            callback=eval_callback,
            progress_bar=True,
            tb_log_name=f"8x10x10--2400--1500000--[SEMI_RANDOM]--[TUNING]--{trial.number}"
        )

        # Get the mean reward from the last evaluation
        mean_reward = eval_callback.best_mean_reward

        return mean_reward

    except Exception as e:
        # Handle any errors during training
        print(f"Trial failed: {e}")
        return float('-inf')
    finally:
        # Clean up
        if env:
            env.close()
        if eval_env:
            eval_env.close()

def create_importance_plots(study):
    """Create and save visualization plots."""

    # Plot parameter importances
    param_importance_fig = plot_param_importances(study)
    param_importance_fig.write_image(f"{plots_dir}/parameter_importance.png")

    # Plot optimization history
    optimization_history_fig = plot_optimization_history(study)
    optimization_history_fig.write_image(f"{plots_dir}/optimization_history.png")

    # Create correlation matrix
    param_importance = optuna.importance.get_param_importances(study)

    # Save importance scores to file
    with open(f"{plots_dir}/parameter_importance_scores.txt", "w") as f:
        f.write("Parameter Importance Scores:\n")
        for param, importance in param_importance.items():
            f.write(f"{param}: {importance:.4f}\n")

def optimize_hyperparameters(n_trials=50):
    """Run the hyperparameter optimization."""

    # Determine number of parallel jobs and environments per trial
    try:
        total_cores = multiprocessing.cpu_count()
    except NotImplementedError:
        total_cores = 1

    # Use one job at a time, and dedicate all cores to its parallel environments
    n_envs_per_trial = total_cores
    n_jobs = 1

    print(f"Total cores: {total_cores}")
    print(f"Running optimization with {n_jobs} trial at a time.")
    print(f"Each trial will use {n_envs_per_trial} parallel environments.")

    study = optuna.create_study(
        study_name="8x10x10--2400--1500000--[SEMI_RANDOM]--[TUNING]--",
        direction="maximize",
        storage="sqlite:///hyperparameter_optimization.db",
        load_if_exists=True
    )

    study.optimize(
        lambda trial: objective(trial, n_envs=n_envs_per_trial),
        n_trials=n_trials,
        n_jobs=n_jobs,
        show_progress_bar= True
    )

    print("Best trial:")
    trial = study.best_trial

    print(f"Value: {trial.value}")
    print("Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

    # Create visualization plots
    create_importance_plots(study)

    return study.best_params

if __name__ == "__main__":
    best_params = optimize_hyperparameters(n_trials=50)

    # Save best parameters to a file
    with open("best_hyperparameters.txt", "w") as f:
        f.write("Best Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")