import optuna
import os
from hyperparameter_tuning import create_importance_plots
import traceback

# Ensure the plots directory exists
plots_dir = "optimization_plots"
os.makedirs(plots_dir, exist_ok=True)

try:
    # Load the existing study from the database
    study = optuna.load_study(
        study_name="ppo_optimization",
        storage="sqlite:///hyperparameter_optimization.db"
    )

    # Print some basic information about the study
    print(f"Study name: {study.study_name}")
    print(f"Number of completed trials: {len(study.trials)}")
    print(f"Best value: {study.best_value}")
    print("Best parameters:")
    for key, value in study.best_params.items():
        print(f"    {key}: {value}")

    # Create a custom version of the importance plots function with error handling
    try:
        # Generate the plots
        from optuna.visualization import plot_param_importances, plot_optimization_history

        # Plot parameter importances
        print("Generating parameter importance plot...")
        param_importance_fig = plot_param_importances(study)
        param_importance_html = f"{plots_dir}/parameter_importance.html"
        param_importance_fig.write_html(param_importance_html)
        print(f"Parameter importance plot saved to {param_importance_html}")

        # Plot optimization history
        print("Generating optimization history plot...")
        optimization_history_fig = plot_optimization_history(study)
        optimization_history_html = f"{plots_dir}/optimization_history.html"
        optimization_history_fig.write_html(optimization_history_html)
        print(f"Optimization history plot saved to {optimization_history_html}")

        # Create correlation matrix
        print("Calculating parameter importances...")
        param_importance = optuna.importance.get_param_importances(study)

        # Save importance scores to file
        importance_file = f"{plots_dir}/parameter_importance_scores.txt"
        print(f"Saving importance scores to {importance_file}")
        with open(importance_file, "w") as f:
            f.write("Parameter Importance Scores:\n")
            for param, importance in param_importance.items():
                f.write(f"{param}: {importance:.4f}\n")

        print(f"All plots and data have been generated in the '{plots_dir}' directory.")

    except Exception as e:
        print(f"Error generating plots: {e}")
        print("Detailed traceback:")
        traceback.print_exc()

except Exception as e:
    print(f"Error loading study: {e}")
    traceback.print_exc()