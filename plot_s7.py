
import numpy as np
import matplotlib.pyplot as plt

from common.interfaces import load_split
from common.dead_reckoning import DeadReckoning
from kalmannet.model import KalmanNetEstimator

# Load trajectory and trained model
trajectory = load_split("data/S7/test.npz")[0]

obs = trajectory.obs
x_true = trajectory.x_true

model = KalmanNetEstimator(
    checkpoint="checkpoints/kalmannet_S7_seed0.pt"
)

x_hat = model.run(obs).x_hat
x_dr = DeadReckoning().run(obs).x_hat

# Time and position errors
t = np.arange(len(x_true)) * obs.dt

error_knet = np.linalg.norm(
    x_hat[:, :2] - x_true[:, :2], axis=1
)

error_dr = np.linalg.norm(
    x_dr[:, :2] - x_true[:, :2], axis=1
)

# Visualization
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Robot trajectory
ax[0].plot(
    x_true[:, 0], x_true[:, 1],
    "k-", label="Ground Truth"
)

ax[0].plot(
    x_dr[:, 0], x_dr[:, 1],
    "r--", label="Dead Reckoning"
)

ax[0].plot(
    x_hat[:, 0], x_hat[:, 1],
    "b--", label="KalmanNet"
)

ax[0].scatter(
    obs.landmarks[:, 0],
    obs.landmarks[:, 1],
    marker="*", s=150,
    color="orange", label="Landmarks"
)

ax[0].set_title("Robot Trajectory Estimation")
ax[0].set_xlabel("X Position (m)")
ax[0].set_ylabel("Y Position (m)")
ax[0].axis("equal")
ax[0].grid(True)
ax[0].legend()

# Position error
ax[1].plot(t, error_dr, "r", label="Dead Reckoning")
ax[1].plot(t, error_knet, "b", label="KalmanNet")

ax[1].set_title("Position Estimation Error")
ax[1].set_xlabel("Time (s)")
ax[1].set_ylabel("Position Error (m)")
ax[1].grid(True)
ax[1].legend()

plt.tight_layout()
plt.savefig("S7_visualization.png", dpi=300)
plt.show()
