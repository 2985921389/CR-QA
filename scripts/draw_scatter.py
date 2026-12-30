"""Compare predicted image scores with human judgments."""
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
from scipy import optimize
import numpy as np

parser = argparse.ArgumentParser(description='Plot predictions against ground truth')
parser.add_argument('--csv_path', type=str, default='./outputs_bid_eval/inference_results.csv',
                    help='CSV path (default: inference_results.csv)')
parser.add_argument('--save_path', type=str, default='./save_scatter/scatter_plot.png',
                    help='Output plot (default: scatter_plot.png)')
args = parser.parse_args()

df = pd.read_csv(args.csv_path)
pred = df['Predictions'].values
gt_raw = df['Ground_Truth'].values

def logistic_func(x, beta_1, beta_2, beta_3, beta_4):

    return beta_1 * (0.5 - 1 / (1 + np.exp(beta_2 * (x - beta_3)))) + beta_4

gt_min, gt_max = gt_raw.min(), gt_raw.max()

gt_norm = (gt_raw - gt_min) / (gt_max - gt_min) * 5

try:

    p0 = [5, 1, 2.5, 0]
    params, _ = optimize.curve_fit(logistic_func, gt_norm, pred, p0=p0, maxfev=10000)
    beta_1, beta_2, beta_3, beta_4 = params

    x_smooth_raw = np.linspace(gt_raw.min(), gt_raw.max(), 300)

    x_smooth_norm = (x_smooth_raw - gt_min) / (gt_max - gt_min) * 5
    y_fit = logistic_func(x_smooth_norm, beta_1, beta_2, beta_3, beta_4)

except Exception as e:
    print(f"Curve fitting failed: {e}. Using a linear fit.")
    x_smooth_raw = np.linspace(gt_raw.min(), gt_raw.max(), 300)
    y_fit = x_smooth_raw

plt.figure(figsize=(8, 6))

plt.scatter(gt_raw, pred, alpha=0.6, edgecolors='w', linewidth=0.5, zorder=2, label='Data Points')

plt.plot(x_smooth_raw, y_fit, color='red', linewidth=2, zorder=3, label='Fitted Curve')

plt.xlabel('Ground Truth MOS', fontsize=12)
plt.ylabel('Predicted Scores', fontsize=12)
plt.title('Scatter Plot with Non-linear Fitting', fontsize=14)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

save_dir = os.path.dirname(args.save_path)
if save_dir and not os.path.exists(save_dir):
    os.makedirs(save_dir)
plt.savefig(args.save_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to: {args.save_path}")
