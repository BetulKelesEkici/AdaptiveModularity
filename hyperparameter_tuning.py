import optuna
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from train_rl import make_env
import os
from optuna.visualization import plot_param_importances, plot_optimization_history

# Create directories for saving models and logs
models_dir = "models"
logs_dir = "logs"
plots_dir = "optimization_plots"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

def objective(trial):
    """Optuna objective function to optimize hyperparameters."""

    # Define the hyperparameter search space
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    n_steps = trial.suggest_int("n_steps", 1024, 8192, log=True)
    batch_size = trial.suggest_int("batch_size", 32, 256, log=True)
    n_epochs = trial.suggest_int("n_epochs", 3, 10)
    gamma = trial.suggest_float("gamma", 0.9, 0.9999)
    gae_lambda = trial.suggest_float("gae_lambda", 0.9, 0.999)
    clip_range = trial.suggest_float("clip_range", 0.1, 0.4)

    # Environment configuration
    DEFAULT_ENV_CONFIG = {
        "NUM_OF_FLOORS": 4,
        "NUM_OF_ROWS": 10,
        "NUM_OF_COLUMNS": 10,
        "MAX_STEPS": 400,
    }

    # Create environments
    env = make_env("train", None, DEFAULT_ENV_CONFIG)
    eval_env = make_env("eval", None, DEFAULT_ENV_CONFIG)

    # Create evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{models_dir}/trial_{trial.number}",
        log_path=logs_dir,
        eval_freq=5000,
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
        tensorboard_log=logs_dir,
        verbose=0
    )

    try:
        # Train the model
        model.learn(
            total_timesteps=500_000,  # Reduced timesteps for faster optimization
            callback=eval_callback,
            progress_bar=True
        )

        # Get the mean reward from the last evaluation
        mean_reward = eval_callback.best_mean_reward

        # Clean up
        env.close()
        eval_env.close()

        return mean_reward

    except Exception as e:
        # Handle any errors during training
        print(f"Trial failed: {e}")
        return float('-inf')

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

    study = optuna.create_study(
        study_name="ppo_optimization",
        direction="maximize",
        storage="sqlite:///hyperparameter_optimization.db",
        load_if_exists=True
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=-1,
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
    best_params = optimize_hyperparameters(n_trials=25)

    # Save best parameters to a file
    with open("best_hyperparameters.txt", "w") as f:
        f.write("Best Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")