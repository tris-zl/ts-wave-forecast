import numpy as np

def simulate_shift(shift_seconds=8*3600, lam_per_sec=100/3600,
                   mu_log=3.8, sigma_log=0.25, p_exc=0.05, exc_delay=30.0,
                   c_labor_hr=40.0, c_hw_hr=15.0, c_ai_task=0.05):
    # 1. Generate task arrival times across the shift
    t, arrivals = 0.0, []
    while True:
        t += np.random.exponential(1.0 / lam_per_sec)
        if t > shift_seconds:
            break
        arrivals.append(t)

    # 2. Track when each of the 2 robots becomes free
    robot_free_at = [0.0, 0.0]
    completed_tasks, total_wait_sec = 0, 0.0

    for arr in arrivals:
        idx = int(np.argmin(robot_free_at))          # pick earliest free robot
        start = max(arr, robot_free_at[idx])         # wait in queue if both busy
        total_wait_sec += start - arr

        service = np.random.lognormal(mu_log, sigma_log)
        if np.random.rand() < p_exc:                 # optional exception delay
            service += exc_delay

        robot_free_at[idx] = start + service
        completed_tasks += 1

    # 3. Simple shift net savings vs. manual baseline (assuming 1 task = baseline_sec)
    baseline_sec = 75.0
    hours_saved = max(0.0, (completed_tasks * baseline_sec - completed_tasks * np.exp(mu_log)) / 3600.0)
    gross_savings = c_labor_hr * hours_saved
    run_cost = (c_hw_hr * (shift_seconds / 3600.0)) + (c_ai_task * completed_tasks)
    net_savings = gross_savings - run_cost

    return completed_tasks, total_wait_sec / max(1, len(arrivals)), net_savings

# Run Monte Carlo over N shifts (drawing uncertain parameters/costs per shift)
results = np.array([simulate_shift() for _ in range(1000)])

for i, label in enumerate(["completed_tasks", "avg_wait_sec", "net_savings"]):
    col = results[:, i]
    print(f"{label}: mean={col.mean():.2f}, std={col.std():.2f}, "
          f"p5={np.percentile(col,5):.2f}, p95={np.percentile(col,95):.2f}")
