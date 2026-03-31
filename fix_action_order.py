"""Fix action joint ordering in existing LeRobot v3.0 datasets.

The forward_position_controller publishes commands as [j1..j7, gripper]
but /joint_states (observation.state) uses [gripper, j1..j7].

This script rewrites the action column in data parquet files to match
the state ordering: rotate gripper from index 7 to index 0 for each arm.

Before: action = [L_j1..L_j7, L_grip, R_j1..R_j7, R_grip]
After:  action = [L_grip, L_j1..L_j7, R_grip, R_j1..R_j7]

Usage:
    python fix_action_order.py <dataset_path>
    python fix_action_order.py ./data/anvil_openarm_new
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def fix_action(action_arr):
    """Rotate [j1..j7, grip] -> [grip, j1..j7] for each arm."""
    a = np.array(action_arr, dtype=np.float32)
    left = a[:8]   # [L_j1..L_j7, L_grip]
    right = a[8:]  # [R_j1..R_j7, R_grip]
    fixed = np.concatenate([
        [left[-1]], left[:-1],   # [L_grip, L_j1..L_j7]
        [right[-1]], right[:-1], # [R_grip, R_j1..R_j7]
    ])
    return fixed.tolist()


def main():
    if len(sys.argv) < 2:
        print("Usage: python fix_action_order.py <dataset_path>")
        sys.exit(1)

    dataset_path = Path(sys.argv[1])
    data_dir = dataset_path / "data"

    if not data_dir.exists():
        print(f"Error: {data_dir} does not exist")
        sys.exit(1)

    pq_files = sorted(data_dir.rglob("*.parquet"))
    if not pq_files:
        print("No parquet files found in data/")
        sys.exit(1)

    for pq_file in pq_files:
        print(f"Processing {pq_file}...")
        table = pq.read_table(str(pq_file))

        if "action" not in table.column_names:
            print(f"  Skipping — no 'action' column")
            continue

        actions = table.column("action")
        num_rows = len(actions)

        # Show before sample
        if num_rows > 0:
            sample = actions[0].as_py()
            print(f"  Before [0]: [{sample[0]:.4f}, {sample[1]:.4f}, ... {sample[7]:.4f}, {sample[8]:.4f}, ...]")

        # Fix all rows
        fixed_actions = []
        for i in range(num_rows):
            row = actions[i].as_py()
            fixed_actions.append(fix_action(row))

        # Show after sample
        if fixed_actions:
            s = fixed_actions[0]
            print(f"  After  [0]: [{s[0]:.4f}, {s[1]:.4f}, ... {s[7]:.4f}, {s[8]:.4f}, ...]")

        # Replace the action column, matching the original schema type
        col_idx = table.column_names.index("action")
        original_type = table.schema.field(col_idx).type
        new_action_col = pa.array(fixed_actions, type=original_type)
        table = table.set_column(col_idx, table.schema.field(col_idx), new_action_col)

        # Write back
        pq.write_table(table, str(pq_file), compression="snappy", use_dictionary=True)
        print(f"  Fixed {num_rows} rows")

    print("\nDone! Action arrays now match state ordering: [grip, j1..j7] per arm.")


if __name__ == "__main__":
    main()
