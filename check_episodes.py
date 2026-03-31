import pyarrow.parquet as pq
import numpy as np

root = "./data/anvil_openarm"
t = pq.read_table(root + "/data/chunk-000/file-000.parquet")

names = [
    "follower_l_finger_joint1", "follower_l_joint1", "follower_l_joint2",
    "follower_l_joint3", "follower_l_joint4", "follower_l_joint5",
    "follower_l_joint6", "follower_l_joint7",
    "follower_r_finger_joint1", "follower_r_joint1", "follower_r_joint2",
    "follower_r_joint3", "follower_r_joint4", "follower_r_joint5",
    "follower_r_joint6", "follower_r_joint7",
]

for ep_idx in range(3):
    states = []
    actions = []
    for i in range(t.num_rows):
        if t.column("episode_index")[i].as_py() == ep_idx:
            states.append(t.column("observation.state")[i].as_py())
            actions.append(t.column("action")[i].as_py())

    states = np.array(states)
    actions = np.array(actions)

    print("=== EPISODE %d (%d frames) ===" % (ep_idx, len(states)))
    print("\nOBSERVATION.STATE:")
    for j in range(states.shape[1]):
        mn = states[:, j].min()
        mx = states[:, j].max()
        rng = mx - mn
        moved = "YES" if rng > 0.01 else "flat"
        print("  [%2d] %-28s  min=%8.4f  max=%8.4f  range=%8.4f  %s" % (j, names[j], mn, mx, rng, moved))

    print("\nACTION:")
    for j in range(actions.shape[1]):
        mn = actions[:, j].min()
        mx = actions[:, j].max()
        rng = mx - mn
        moved = "YES" if rng > 0.01 else "flat"
        print("  [%2d]  min=%8.4f  max=%8.4f  range=%8.4f  %s" % (j, mn, mx, rng, moved))
    print()

    print("what is 'YES' " if rng>0.01 else "flat")
    mn = actions[:, j].min()
    mx = actions[:, j].max()
