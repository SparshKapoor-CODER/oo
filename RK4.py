# RK4.py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

# Constants in SI units
G = 6.6743e-11  # Gravitational constant
L0 = 1.495978707e11  # 1 AU in meters
M0 = 1.989e30    # Solar mass in kg
T0 = np.sqrt(L0**3 / (G * M0))  # Time scale
V0 = L0 / T0     # Velocity scale
SUN_RADIUS = 6.96e8  # Solar radius in meters

class ThreeBodySimulator3D:
    def __init__(self, masses, positions, velocities, dt=0.1):
        self.masses = np.array(masses)
        self.n = 3
        self.dt = dt
        self.pos = np.array(positions, dtype=float)
        self.vel = np.array(velocities, dtype=float)
        self.trajectories = [self.pos.copy()]
        self.energies = [self.compute_energy()]
        self.stored_steps = [0]

    def compute_accelerations(self, pos):
        acc = np.zeros_like(pos)
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    r = pos[j] - pos[i]
                    dist = np.linalg.norm(r)
                    if dist < 1e-10:
                        dist = 1e-10
                    acc[i] += G * self.masses[j] * r / dist**3
        return acc

    def rk4_step(self):
        dt = self.dt

        def derivatives(p, v):
            a = self.compute_accelerations(p)
            return v, a

        p1, v1 = self.pos, self.vel
        dp1, dv1 = derivatives(p1, v1)

        p2, v2 = p1 + 0.5 * dt * dp1, v1 + 0.5 * dt * dv1
        dp2, dv2 = derivatives(p2, v2)

        p3, v3 = p1 + 0.5 * dt * dp2, v1 + 0.5 * dt * dv2
        dp3, dv3 = derivatives(p3, v3)

        p4, v4 = p1 + dt * dp3, v1 + dt * dv3
        dp4, dv4 = derivatives(p4, v4)

        self.pos += (dt / 6) * (dp1 + 2*dp2 + 2*dp3 + dp4)
        self.vel += (dt / 6) * (dv1 + 2*dv2 + 2*dv3 + dv4)

    def run(self, steps=100000, store_every=100):
        for step_index in range(1, steps+1):
            self.rk4_step()
            
            # Store state periodically and at final step
            if step_index % store_every == 0 or step_index == steps:
                self.trajectories.append(self.pos.copy())
                self.energies.append(self.compute_energy())
                self.stored_steps.append(step_index)

    def get_trajectories(self):
        return np.array(self.trajectories)
    
    def compute_energy(self):
        ke = 0.5 * np.sum(self.masses * np.sum(self.vel**2, axis=1))
        pe = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                r = np.linalg.norm(self.pos[i] - self.pos[j])
                pe += -G * self.masses[i] * self.masses[j] / max(r, 1e-10)
        return ke + pe  # Should now be negative


# -------- Run & Animate --------
if __name__ == "__main__":
    masses = [1.0*M0, 0.001*M0, 0.0001*M0]  # In solar masses
    positions = [[0.0, 0.0, 0.0], [L0, 0.0, 0.0], [1.5*L0, 0.0, 0.0]]  # In AU
    velocities = [[0.0, 0.0, 0.0], [0.0, 0.5*V0, 0.0], [0.0, 0.4*V0, 0.0]]  # In AU/time-unit




    sim = ThreeBodySimulator3D(masses, positions, velocities)
    sim.run(steps=5000000, store_every=10)
    traj = sim.get_trajectories()

    # Animation
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim(-299195741400, 299195741400)
    ax.set_ylim(-299195741400, 299195741400)
    ax.set_zlim(-299195741400, 299195741400)
    ax.set_title("3D Three-Body Simulation (Animated)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Create points and trails
    points = [ax.plot([], [], [], 'o', label=f"Body {i+1}")[0] for i in range(3)]
    trails = [ax.plot([], [], [], '-', lw=1)[0] for _ in range(3)]
    ax.legend()

    def update(frame):
        for i in range(3):
            # Current position
            x, y, z = traj[frame, i]
            points[i].set_data([x], [y])
            points[i].set_3d_properties([z])
            # Trail (show entire history up to current frame)
            trails[i].set_data(traj[:frame+1, i, 0], traj[:frame+1, i, 1])
            trails[i].set_3d_properties(traj[:frame+1, i, 2])
        return points + trails

    ani = FuncAnimation(fig, update, frames=len(traj), interval=50, blit=True)
    
    # Energy plot
    plt.figure()
    plt.plot(sim.stored_steps, sim.energies)
    plt.title("Total Energy Over Time")
    plt.xlabel("Simulation Step")
    plt.ylabel("Energy (Joules)")
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))  # Critical fix
    plt.grid(True)

    plt.show()
