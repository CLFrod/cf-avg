# Six PPO dynamics conditions

PPO RUNS: Hopper-v4, Ant-v4 and Humanoid-v4 with seeds 42–46. Every run starts with default physics. The interventions take effect before the action at 6,000,000. then, 6M under the new settings. The episode and PPO rollout continue through the change.

| Condition | Second half of training |
|---|---|
| `base` | Continue with default physics and health criteria. |
| `moon_gravity` | Set vertical gravity to −1.62 m/s². Use the original health criteria. |
| `moon_adapted_angle_pm0.5` | Set the same Moon gravity and widen the healthy range. Hopper uses torso pitch from −0.5 to +0.5 radians. Ant uses torso height from 0.2 to 2.5 m. Humanoid uses torso height from 1.0 to 3.5 m. These settings change when the environment considers the agent healthy. |
| `gear_x2` | Double every actuator's original gear, doubling the torque per unit of control for these motors. |
| `slippery_friction_x0.3` | Multiply sliding, spinning and rolling friction by 0.3 for every geom, including the floor and the robot. |
| `heavy_mass_x2` | Double every body's original mass and inertia and recompute MuJoCo's derived model constants. |