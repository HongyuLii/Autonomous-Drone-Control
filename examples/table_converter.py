import json
import pandas as pd

# Load the JSON data
with open("experiment_results_mpc_25wp_3step.json", "r") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# Expand the target list into separate columns
target_df = pd.DataFrame(df['target'].tolist(), columns=['target_x', 'target_y', 'target_z'])
df = pd.concat([df.drop(columns=['target']), target_df], axis=1)

# Group by obs_index
grouped = df.groupby('obs_index')

# Compute summary statistics per obstacle setup
summary = grouped.agg(
    num_targets=('target_index', 'count'),
    num_success=('status', lambda x: (x == 1).sum()),
    num_crash=('status', lambda x: (x == 2).sum()),
    num_timeout=('status', lambda x: (x == 3).sum()),
    num_out_of_bounds=('status', lambda x: (x == 4).sum()),
    num_no_path=('status', lambda x: (x == 5).sum()),
    avg_error=('avg_error', 'mean'),
    max_error=('max_error', 'max')
).reset_index()

# Save summary
summary.to_csv("summary_by_obstacle_100_MPC_25wp_3step.csv", index=False)
print(summary)
